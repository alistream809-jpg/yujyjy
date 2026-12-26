#include <QtWidgets>
#include <QtXml>
#include <QtOpenGL>
#include <QOpenGLExtraFunctions>

struct Fx { QString file; QVariantMap v; };
struct Layer { QString name; QImage img; double start = 0, len = 5; bool on = true; QList<Fx> fx;
    QString video; double in = 0, src = 1e9; int uid = 0; };
static int nextUid = 1;
static QString tool(const QString &n) {
    QString p = QStandardPaths::findExecutable(n, {QCoreApplication::applicationDirPath()});
    return p.isEmpty() ? QStandardPaths::findExecutable(n) : p;
}
// One FFmpeg pipe per video layer: reads forward, restarts only on a jump.
struct Decoder {
    QProcess p; int next = -1000, have = -1; QByteArray buf; QImage last;
    ~Decoder() { p.kill(); p.waitForFinished(500); }
    QImage get(const QString &file, int n, QSize s) {
        if (n == have) return last;
        if (n < next || n > next + 45) {
            p.kill(); p.waitForFinished(500); buf.clear(); next = n;
            QString size = QString("%1:%2").arg(s.width()).arg(s.height());
            p.start(tool("ffmpeg"), {"-v", "quiet", "-nostdin", "-ss", QString::number(n / 30.0), "-i", file, "-an", "-vf",
                "fps=30,scale=" + size + ":force_original_aspect_ratio=decrease,format=rgba,pad=" + size + ":(ow-iw)/2:(oh-ih)/2:color=black@0",
                "-f", "rawvideo", "-"});
        }
        const int bytes = s.width() * s.height() * 4;
        while (next <= n) {
            while (buf.size() < bytes) {
                if (!p.bytesAvailable() && !p.waitForReadyRead(3000)) return last;
                buf += p.read(bytes - buf.size());
            }
            if (next++ == n) { last = QImage((const uchar *)buf.constData(), s.width(), s.height(), QImage::Format_RGBA8888).convertToFormat(QImage::Format_RGBA8888_Premultiplied); have = n; }
            buf.clear();
        }
        return last;
    }
};
static QHash<QString, QDomElement> effects;
static QList<QDomDocument> docs;
static QList<Layer> L;            // index 0 = top layer
static int sel = -1;
static double now = 0;
static QSize COMP(640, 360);              // preview size
static QCache<int, QImage> cache(600 * 1024); // rendered frames, cost in KB

static QVector<float> nums(QString s) { QVector<float> r; for (auto &p : s.split(',')) r << p.toFloat(); r.resize(4); return r; }

// Runs the XML effect shaders on the GPU.
struct Renderer {
    QOffscreenSurface surf; QOpenGLContext ctx; QOpenGLVertexArrayObject vao;
    QHash<QString, QOpenGLShaderProgram *> progs; QString error; QHash<int, QSharedPointer<Decoder>> dec;
    void init() {
        QSurfaceFormat f; f.setVersion(3, 3); f.setProfile(QSurfaceFormat::CoreProfile);
        ctx.setFormat(f); ctx.create(); surf.setFormat(ctx.format()); surf.create();
        ctx.makeCurrent(&surf); vao.create();
    }
    QOpenGLShaderProgram *program(const QString &file) {
        if (progs.contains(file)) return progs[file];
        QDomElement root = effects[file];
        QString head = "#version 330 core\nin vec2 acScreenNorm;out vec4 fragColor;"
            "uniform float acTime,acAspect;uniform vec2 acResolution,acTexelSize;uniform float acEscalaDePixel;"
            "uniform int acPass,acRascunho,acEntradaDePe;\nvec2 acTela(vec2 p){return p;}\n";
        for (auto e = root.firstChildElement("params").firstChildElement(); !e.isNull(); e = e.nextSiblingElement()) {
            QString t = e.tagName(), id = e.attribute("id");
            QString type = t == "texture" ? "sampler2D" : t == "selector" ? "int" : t == "switch" ? "bool"
                : t == "color" ? "vec4" : t == "point" ? "vec2" : t == "hue-disc" ? "vec3" : "float";
            head += "uniform " + type + " " + id + ";\n";
        }
        auto *p = new QOpenGLShaderProgram;
        bool ok = p->addShaderFromSourceCode(QOpenGLShader::Vertex, "#version 330 core\nout vec2 acScreenNorm;void main(){"
                "vec2 v=vec2((gl_VertexID<<1)&2,gl_VertexID&2);acScreenNorm=v;gl_Position=vec4(v*2.0-1.0,0,1);}")
            && p->addShaderFromSourceCode(QOpenGLShader::Fragment, head + root.firstChildElement("shader").text())
            && p->link();
        if (!ok) { error = p->log(); delete p; p = nullptr; }
        return progs[file] = p;
    }
    QImage apply(const QImage &in, const Fx &fx) {
        ctx.makeCurrent(&surf);
        auto *p = program(fx.file); if (!p) return in;
        auto *gl = ctx.extraFunctions();
        QOpenGLTexture src(in.convertToFormat(QImage::Format_RGBA8888_Premultiplied), QOpenGLTexture::DontGenerateMipMaps);
        src.setWrapMode(QOpenGLTexture::ClampToEdge); src.setMinMagFilters(QOpenGLTexture::Linear, QOpenGLTexture::Linear);
        QImage black(1, 1, QImage::Format_RGBA8888); black.fill(Qt::transparent);
        QOpenGLTexture empty(black, QOpenGLTexture::DontGenerateMipMaps);
        QDomElement root = effects[fx.file], params = root.firstChildElement("params");
        QHash<QString, QSharedPointer<QOpenGLFramebufferObject>> buf;
        auto make = [&](double scale) {
            QSize s(qMax(1, int(in.width() * scale)), qMax(1, int(in.height() * scale)));
            QSharedPointer<QOpenGLFramebufferObject> f(new QOpenGLFramebufferObject(s, QOpenGLFramebufferObject::NoAttachment, GL_TEXTURE_2D, GL_RGBA16F));
            f->bind(); gl->glClearColor(0, 0, 0, 0); gl->glClear(GL_COLOR_BUFFER_BIT);
            gl->glBindTexture(GL_TEXTURE_2D, f->texture());
            gl->glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            gl->glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            gl->glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            gl->glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            return f; };
        QHash<QString, double> scales;
        for (auto e = params.firstChildElement("texture"); !e.isNull(); e = e.nextSiblingElement("texture"))
            if (e.attribute("src") == "buffer") { auto id = e.attribute("id"); scales[id] = e.attribute("scale", "1").toDouble(); buf[id] = make(scales[id]); }
        QStringList passes;
        for (auto e = root.firstChildElement("passes").firstChildElement("pass"); !e.isNull(); e = e.nextSiblingElement("pass")) passes << e.attribute("target");
        if (passes.isEmpty()) passes << "";
        auto out = make(1);
        p->bind(); vao.bind();
        for (int i = 0; i < passes.size(); ++i) {
            auto target = passes[i].isEmpty() ? out : make(scales.value(passes[i], 1));
            target->bind(); gl->glViewport(0, 0, target->width(), target->height());
            int unit = 0;
            for (auto e = params.firstChildElement(); !e.isNull(); e = e.nextSiblingElement()) {
                QString t = e.tagName(), id = e.attribute("id");
                int loc = p->uniformLocation(id); if (loc < 0) continue;
                QString val = fx.v.value(id, e.attribute("default")).toString();
                if (t == "texture") {
                    gl->glActiveTexture(GL_TEXTURE0 + unit);
                    GLuint tex = buf.contains(id) ? buf[id]->texture() : e.attribute("src") == "backdrop" ? empty.textureId() : src.textureId();
                    gl->glBindTexture(GL_TEXTURE_2D, tex); p->setUniformValue(loc, unit++);
                } else if (t == "selector") p->setUniformValue(loc, val.toInt());
                else if (t == "switch") p->setUniformValue(loc, int(val == "true"));
                else if (t == "color") { QColor c(val); gl->glUniform4f(loc, c.redF(), c.greenF(), c.blueF(), c.alphaF()); }
                else if (t == "point") { auto n = nums(fx.v.value(id, e.attribute("defaultX") + "," + e.attribute("defaultY")).toString()); gl->glUniform2f(loc, n[0], n[1]); }
                else if (t == "hue-disc") { auto n = nums(val); gl->glUniform3f(loc, n[0], n[1], n[2]); }
                else p->setUniformValue(loc, val.toFloat());
            }
            p->setUniformValue("acPass", i); p->setUniformValue("acTime", float(now));
            p->setUniformValue("acAspect", float(in.width()) / in.height());
            p->setUniformValue("acResolution", QVector2D(in.width(), in.height()));
            p->setUniformValue("acTexelSize", QVector2D(1.f / in.width(), 1.f / in.height()));
            p->setUniformValue("acEscalaDePixel", in.height() / 1080.f);
            gl->glDrawArrays(GL_TRIANGLES, 0, 3);
            if (!passes[i].isEmpty()) buf[passes[i]] = target;
        }
        QImage r = out->toImage(false); r.reinterpretAsFormat(QImage::Format_RGBA8888_Premultiplied);
        QOpenGLFramebufferObject::bindDefault();
        return r;
    }
    QImage frame() {
        QImage comp(COMP, QImage::Format_RGBA8888_Premultiplied); comp.fill(Qt::black);
        for (int i = L.size() - 1; i >= 0; --i) {
            const Layer &l = L[i];
            if (!l.on || now < l.start || now >= l.start + l.len) continue;
            QImage c(COMP, comp.format()); c.fill(Qt::transparent);
            QImage s;
            if (l.video.isEmpty()) s = l.img.scaled(COMP, Qt::KeepAspectRatio, Qt::SmoothTransformation);
            else {
                auto &d = dec[l.uid]; if (!d) d.reset(new Decoder);
                s = d->get(l.video, qRound((now - l.start + l.in) * 30), COMP);
            }
            { QPainter q(&c); q.drawImage((COMP.width() - s.width()) / 2, (COMP.height() - s.height()) / 2, s); }
            for (const Fx &f : l.fx) c = apply(c, f);
            QPainter q(&comp); q.drawImage(0, 0, c);
        }
        return comp;
    }
};

// Timeline: drag bars to move, edges to trim, red line to scrub. Ctrl+wheel zooms, wheel scrolls.
struct Timeline : QWidget {
    std::function<void()> changed, edited, selected, pause;
    int mode = 0; double grab = 0, zoom = 30, offset = 0;
    static constexpr int H = 34, NAME = 220, TOP = 30;
    Timeline() { setMinimumHeight(TOP + H * 4); setMouseTracking(true); }
    double X(double t) const { return NAME + (t - offset) * zoom; }
    double T(double x) const { return qBound(0.0, offset + (x - NAME) / zoom, total()); }
    static double total() { double e = 300; for (auto &l : L) e = qMax(e, l.start + l.len); return e; }
    static QString clockText(double t) { return QString("%1:%2").arg(int(t) / 60).arg(int(t) % 60, 2, 10, QChar('0')); }
    void paintEvent(QPaintEvent *) override {
        QPainter q(this); q.fillRect(rect(), QColor("#1b1c20"));
        q.save(); q.setClipRect(NAME, 0, width() - NAME, height());
        double step = 1; for (double s : {1, 2, 5, 10, 30, 60}) { step = s; if (s * zoom >= 55) break; }
        q.setPen(QColor("#8a8d96"));
        for (double t = std::floor(offset / step) * step; t <= total() && X(t) < width(); t += step) {
            q.drawLine(QPointF(X(t), 16), QPointF(X(t), 24)); q.drawText(QPointF(X(t) + 3, 14), clockText(t)); }
        for (int f : cache.keys()) if (X(f / 30.0) > NAME - 40 && X(f / 30.0) < width())
            q.fillRect(QRectF(X(f / 30.0), 25, zoom / 30 + 1, 3), QColor("#2f9bff"));
        for (int i = 0; i < L.size(); ++i) {
            QRectF bar(X(L[i].start), TOP + i * H + 4, L[i].len * zoom, H - 10);
            q.setPen(Qt::NoPen); q.setBrush(QColor(i == sel ? "#5b7cfa" : L[i].video.isEmpty() ? "#46539a" : "#2e7d72"));
            q.drawRoundedRect(bar, 5, 5);
            q.fillRect(QRectF(bar.left() + 4, bar.top() + 5, 2, bar.height() - 10), Qt::white);
            q.fillRect(QRectF(bar.right() - 6, bar.top() + 5, 2, bar.height() - 10), Qt::white);
        }
        q.fillRect(QRectF(X(now) - 1, 0, 2, height()), QColor("#ff5a5a"));
        q.setBrush(QColor("#ff5a5a")); q.setPen(Qt::NoPen);
        q.drawPolygon(QPolygonF{{X(now) - 6, 16}, {X(now) + 6, 16}, {X(now), 27}});
        q.restore();
        q.setPen(QColor("#e4e6eb")); q.drawText(10, 19, clockText(now) + QString(":%1").arg(qRound(now * 30) % 30, 2, 10, QChar('0')));
        for (int i = 0; i < L.size(); ++i) {
            int y = TOP + i * H;
            q.setBrush(QColor(L[i].on ? "#5b9cff" : "#444")); q.setPen(Qt::NoPen); q.drawEllipse(10, y + 11, 10, 10);
            q.setPen(QColor("#e4e6eb")); q.drawText(QRect(30, y, NAME - 36, H - 2), Qt::AlignVCenter,
                q.fontMetrics().elidedText(L[i].name + (L[i].fx.isEmpty() ? "" : "  fx"), Qt::ElideMiddle, NAME - 36));
        }
    }
    // 0 none, 1 playhead, 2 move, 3 right trim, 4 reorder, 5 left trim, 6 eye
    int hit(QPointF p, int &row) const {
        row = p.y() < TOP ? -1 : int(p.y() - TOP) / H;
        if (p.x() >= NAME && (p.y() < TOP || qAbs(p.x() - X(now)) < 5)) return 1;
        if (row < 0 || row >= L.size()) return 0;
        if (p.x() < 26) return 6;
        if (p.x() < NAME) return 4;
        double a = X(L[row].start), b = X(L[row].start + L[row].len);
        return qAbs(p.x() - b) < 9 ? 3 : qAbs(p.x() - a) < 9 ? 5 : p.x() > a && p.x() < b ? 2 : 0;
    }
    void mousePressEvent(QMouseEvent *e) override {
        if (e->button() != Qt::LeftButton) return;
        int row; mode = hit(e->position(), row);
        if (mode == 1) { pause(); mouseMoveEvent(e); return; }
        if (!mode) return;
        sel = row;
        if (mode == 6) { L[row].on = !L[row].on; mode = 0; edited(); }
        else if (mode == 2) { grab = T(e->position().x()) - L[row].start; setCursor(Qt::ClosedHandCursor); }
        selected(); update();
    }
    void mouseMoveEvent(QMouseEvent *e) override {
        int row; int h = hit(e->position(), row);
        if (!mode) {
            setCursor(h == 3 || h == 5 ? Qt::SizeHorCursor : h ? Qt::PointingHandCursor : Qt::ArrowCursor); return; }
        double x = e->position().x(), t = T(x);
        if (x > width() - 20) offset += 8 / zoom; else if (x < NAME + 10) offset = qMax(0.0, offset - 8 / zoom);
        if (mode == 1) { now = qRound(t * 30) / 30.0; changed(); update(); return; }
        Layer &l = L[sel];
        auto snap = [&](double v) { if (qAbs(v - now) * zoom < 8) return now; return qRound(v * 30) / 30.0; };
        if (mode == 2) l.start = qMax(0.0, snap(t - grab));
        else if (mode == 3) l.len = qBound(0.2, snap(t) - l.start, l.src - l.in);
        else if (mode == 5) {
            double d = qBound(qMax(-l.start, l.video.isEmpty() ? -1e9 : -l.in), snap(t) - l.start, l.len - 0.2);
            l.start += d; l.len -= d; if (!l.video.isEmpty()) l.in += d; }
        int to = qBound(0, int(e->position().y() - TOP) / H, int(L.size()) - 1);
        if ((mode == 2 || mode == 4) && to != sel) { L.move(sel, to); sel = to; }
        edited(); update();
    }
    void mouseReleaseEvent(QMouseEvent *) override { mode = 0; setCursor(Qt::ArrowCursor); }
    void wheelEvent(QWheelEvent *e) override {
        double n = e->angleDelta().y() / 120.0;
        if (e->modifiers() & Qt::ControlModifier) { double t = T(e->position().x()); zoom = qBound(3.0, zoom * std::pow(1.25, n), 300.0); offset = qMax(0.0, t - (e->position().x() - NAME) / zoom); }
        else offset = qBound(0.0, offset - n * 80 / zoom, total());
        update();
    }
};
static Renderer *R;
static QScrollArea *props;
static std::function<void()> refresh, rebuild;

static void showProps() {
    auto *box = new QWidget; auto *form = new QFormLayout(box);
    form->setRowWrapPolicy(QFormLayout::WrapAllRows);
    if (sel < 0 || sel >= L.size() || L[sel].fx.isEmpty()) form->addRow(new QLabel("Select a layer, then add an effect."));
    else for (int k = 0; k < L[sel].fx.size(); ++k) {
        QString file = L[sel].fx[k].file; QVariantMap values = L[sel].fx[k].v;
        auto *del = new QPushButton("✕  " + effects[file].attribute("name-en"));
        QObject::connect(del, &QPushButton::clicked, box, [k] { L[sel].fx.removeAt(k); rebuild(); }, Qt::QueuedConnection);
        form->addRow(del);
        R->ctx.makeCurrent(&R->surf);
        if (!R->program(file)) form->addRow(new QLabel("This effect cannot run yet."));
        QDomElement params = effects[file].firstChildElement("params");
        for (auto e = params.firstChildElement(); !e.isNull(); e = e.nextSiblingElement()) {
            QString tag = e.tagName(), id = e.attribute("id"), name = id, def = e.attribute("default");
            if (tag == "texture") continue;
            name.replace(QRegularExpression("([a-z])([A-Z])"), "\\1 \\2");
            if (!name.isEmpty()) name[0] = name[0].toUpper();
            QString val = values.value(id, def).toString();
            static const QHash<QString, QString> en{{"Limiar","Threshold"},{"Raio","Radius"},{"Intensidade","Intensity"},{"Cauda","Tail"},{"Joelho","Knee"},{"Cor","Color"},{"Dispersao","Dispersion"},{"Comprimir","Compress"},{"So Luz","Glow Only"}};
            name = en.value(name, name);
            auto store = [k, id](const QVariant &v) { L[sel].fx[k].v[id] = v; refresh(); };
            if (tag == "slider" || tag == "spinner") {
                auto *s = new QDoubleSpinBox; s->setDecimals(3);
                s->setRange(e.attribute("min", "0").toDouble(), e.attribute("max", "1").toDouble());
                s->setSingleStep(e.attribute("step", "0.01").toDouble()); s->setValue(val.toDouble());
                auto *bar = new QSlider(Qt::Horizontal); bar->setRange(0, 1000);
                double lo = s->minimum(), span = qMax(s->maximum() - lo, 1e-9);
                bar->setValue(qRound((s->value() - lo) / span * 1000));
                QObject::connect(bar, &QSlider::valueChanged, s, [=](int v) { s->setValue(lo + span * v / 1000); });
                QObject::connect(s, &QDoubleSpinBox::valueChanged, box, [=](double v) {
                    QSignalBlocker b(bar); bar->setValue(qRound((v - lo) / span * 1000)); store(v); });
                auto *row = new QHBoxLayout; row->addWidget(bar, 1); row->addWidget(s);
                form->addRow(name, row);
            } else if (tag == "switch") {
                auto *c = new QCheckBox; c->setChecked(val == "true");
                QObject::connect(c, &QCheckBox::toggled, box, store); form->addRow(name, c);
            } else if (tag == "selector") {
                auto *c = new QComboBox;
                if (e.hasAttribute("options")) {
                    int i = 0; for (auto &o : e.attribute("options").split('|')) c->addItem(o, i++);
                } else for (auto o = e.firstChildElement("choice"); !o.isNull(); o = o.nextSiblingElement("choice"))
                    c->addItem(o.attribute("label"), o.attribute("value").toInt());
                c->setCurrentIndex(c->findData(val.toInt()));
                QObject::connect(c, &QComboBox::currentIndexChanged, box, [=] { store(c->currentData()); });
                form->addRow(name, c);
            } else if (tag == "color") {
                auto *b = new QPushButton(val);
                QObject::connect(b, &QPushButton::clicked, box, [=] {
                    QColor c = QColorDialog::getColor(QColor(b->text()), b, name, QColorDialog::ShowAlphaChannel);
                    if (c.isValid()) { b->setText(c.name(QColor::HexArgb).toUpper()); store(b->text()); } });
                form->addRow(name, b);
            } else { // point, hue-disc
                if (tag == "point") def = e.attribute("defaultX") + "," + e.attribute("defaultY");
                auto *t = new QLineEdit(values.value(id, def).toString());
                QObject::connect(t, &QLineEdit::textChanged, box, store); form->addRow(name, t);
            }
        }
    }
    props->setWidget(box);
}

int main(int argc, char **argv) {
    QApplication app(argc, argv); app.setStyle("Fusion");
    QPalette pal(QColor("#2a2c33"), QColor("#202127"));
    pal.setColor(QPalette::Highlight, QColor("#5b7cfa")); app.setPalette(pal);
    app.setStyleSheet("QMainWindow,QToolBar{background:#141519;border:0}QToolBar{padding:6px;spacing:8px}"
        "QToolButton{padding:6px 14px;border-radius:6px;background:#2a2c33}QToolButton:checked,QToolButton:hover{background:#5b7cfa}"
        "QDockWidget::title{background:#202127;padding:8px}QTreeWidget,QScrollArea{background:#1b1c20;border:0}QTreeWidget::item{padding:4px}");
    R = new Renderer; R->init();
    QMainWindow w; w.setWindowTitle("MOTION X"); w.resize(1440, 850);
    auto *view = new QLabel("Import an image to start (Ctrl+I)"); view->setAlignment(Qt::AlignCenter);
    view->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Ignored); view->setMinimumSize(480, 270);
    view->setStyleSheet("background:#0c0d10;color:#777"); w.setCentralWidget(view);
    auto *fx = new QTreeWidget; fx->setHeaderHidden(true);
    auto *search = new QLineEdit; search->setPlaceholderText("Search effects");
    auto *fxPage = new QWidget; auto *v = new QVBoxLayout(fxPage); v->addWidget(search); v->addWidget(fx);
    props = new QScrollArea; props->setWidgetResizable(true);
    auto *tl = new Timeline;
    QTimer draw; draw.setSingleShot(true); // merges many mouse moves into one render
    QObject::connect(&draw, &QTimer::timeout, [&] {
        if (L.isEmpty()) { view->setText("Import an image or video (Ctrl+I)"); return; }
        int f = qRound(now * 30); QImage img;
        if (auto *c = cache.object(f)) img = *c;
        else { img = R->frame(); cache.insert(f, new QImage(img), img.sizeInBytes() / 1024); tl->update(); }
        view->setPixmap(QPixmap::fromImage(img).scaled(view->size(), Qt::KeepAspectRatio, Qt::FastTransformation));
    });
    refresh = [&] { cache.clear(); draw.start(0); tl->update(); }; // after an edit
    rebuild = [&] { showProps(); refresh(); };
    QTimer timer; QElapsedTimer clock; double from = 0;
    tl->changed = [&] { draw.start(0); }; tl->edited = [] { refresh(); }; tl->selected = [] { showProps(); };
    tl->pause = [&] { timer.stop(); };
    QHash<QString, QTreeWidgetItem *> groups;
    for (const QString &f : QDir(":/effects").entryList(QDir::Files)) {
        QFile file(":/effects/" + f); QDomDocument d;
        if (!file.open(QIODevice::ReadOnly) || !d.setContent(file.readAll())) continue;
        docs << d; QDomElement e = d.documentElement(); effects[f] = e;
        QString cat = e.attribute("category", "other"); cat[0] = cat[0].toUpper();
        if (!groups.contains(cat)) { groups[cat] = new QTreeWidgetItem(fx, {cat}); groups[cat]->setExpanded(true); }
        auto *i = new QTreeWidgetItem(groups[cat], {e.attribute("name-en", e.attribute("name"))});
        i->setData(0, Qt::UserRole, f); i->setToolTip(0, e.attribute("desc-en") + "\n" + f);
    }
    QObject::connect(search, &QLineEdit::textChanged, fx, [fx](const QString &q) {
        for (int g = 0; g < fx->topLevelItemCount(); ++g) {
            auto *grp = fx->topLevelItem(g); bool any = false;
            for (int i = 0; i < grp->childCount(); ++i) {
                bool hit = grp->child(i)->text(0).contains(q, Qt::CaseInsensitive);
                grp->child(i)->setHidden(!hit); any |= hit;
            }
            grp->setHidden(!any);
        } });
    QObject::connect(fx, &QTreeWidget::itemDoubleClicked, fx, [&](QTreeWidgetItem *i) {
        QString f = i->data(0, Qt::UserRole).toString(); if (f.isEmpty()) return;
        if (sel < 0) { QMessageBox::information(&w, "MOTION X", "Import an image first."); return; }
        L[sel].fx << Fx{f, {}}; rebuild(); });
    auto dock = [&](const QString &t, QWidget *c, Qt::DockWidgetArea a) {
        auto *d = new QDockWidget(t, &w); d->setWidget(c); d->setFeatures(a == Qt::LeftDockWidgetArea ? QDockWidget::DockWidgetClosable : QDockWidget::NoDockWidgetFeatures); w.addDockWidget(a, d); return d; };
    w.setCorner(Qt::BottomLeftCorner, Qt::BottomDockWidgetArea); w.setCorner(Qt::BottomRightCorner, Qt::BottomDockWidgetArea);
    auto *d1 = dock("Effects", fxPage, Qt::LeftDockWidgetArea); d1->hide();
    auto *d2 = dock("Properties", props, Qt::RightDockWidgetArea);
    auto *d3 = dock("Timeline", tl, Qt::BottomDockWidgetArea);
    auto *bar = w.addToolBar("Main"); bar->setMovable(false);
    auto add = [&](const QString &p) {
        Layer l; l.name = QFileInfo(p).fileName(); l.uid = nextUid++; l.start = 0; l.img = QImage(p);
        if (l.img.isNull()) {
            QProcess pr; pr.start(tool("ffprobe"), {"-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_type:format=duration", "-of", "default=nw=1", p});
            pr.waitForFinished(10000); QString out = pr.readAllStandardOutput();
            double d = QRegularExpression("duration=([0-9.]+)").match(out).captured(1).toDouble();
            if (!out.contains("codec_type=video") || d <= 0) { QMessageBox::warning(&w, "MOTION X", "Cannot open " + l.name + "\n(FFmpeg must be next to the app.)"); return; }
            l.video = p; l.len = l.src = d;
        }
        L.prepend(l); sel = 0; };
    auto import = [&] {
        timer.stop();
        for (const QString &p : QFileDialog::getOpenFileNames(&w, "Import", {}, "Media (*.mp4 *.mov *.mkv *.avi *.webm *.png *.jpg *.jpeg)")) add(p);
        rebuild(); };
    bar->addAction("Import", QKeySequence("Ctrl+I"), &w, import);
    QAction *t = d1->toggleViewAction(); t->setText("Effects"); bar->addAction(t);
    timer.setTimerType(Qt::PreciseTimer);
    QObject::connect(&timer, &QTimer::timeout, [&] {
        double end = 0; for (auto &l : L) end = qMax(end, l.start + l.len);
        double t = from + clock.elapsed() / 1000.0; // skips frames on slow PCs, never slows down
        if (end > 0 && t >= end) { from = t = 0; clock.restart(); }
        now = std::floor(t * 30) / 30.0;
        if (tl->X(now) > tl->width() - 30 || tl->X(now) < tl->NAME) tl->offset = now;
        tl->update(); draw.start(0); });
    bar->addAction("Play / Pause", QKeySequence(Qt::Key_Space), &w, [&] { if (timer.isActive()) timer.stop(); else { from = now; clock.start(); timer.start(33); } });
    bar->addAction("Split", QKeySequence("S"), &w, [&] {
        if (sel < 0 || sel >= L.size()) return;
        double cut = now - L[sel].start; if (cut <= 0.1 || cut >= L[sel].len - 0.1) return;
        Layer b = L[sel]; b.uid = nextUid++; b.start = now; b.len -= cut; if (!b.video.isEmpty()) b.in += cut;
        L[sel].len = cut; L.insert(sel, b); rebuild(); });
    auto *quality = new QComboBox; quality->addItem("Full preview", 1280); quality->addItem("Half preview (fast)", 640); quality->addItem("Quarter (fastest)", 320);
    quality->setCurrentIndex(1); quality->setFocusPolicy(Qt::NoFocus);
    QObject::connect(quality, &QComboBox::currentIndexChanged, [&] { int wd = quality->currentData().toInt(); COMP = QSize(wd, wd * 9 / 16); R->dec.clear(); refresh(); });
    bar->addAction("Delete layer", QKeySequence::Delete, &w, [&] { if (sel >= 0 && sel < L.size()) { L.removeAt(sel); sel = qMin(sel, int(L.size()) - 1); rebuild(); } });
    bar->addWidget(quality);
    for (auto *b : w.findChildren<QAbstractButton *>()) b->setCursor(Qt::PointingHandCursor);
    quality->setCursor(Qt::PointingHandCursor); fx->viewport()->setCursor(Qt::PointingHandCursor);
    showProps(); refresh(); w.show();
    w.resizeDocks({d2}, {320}, Qt::Horizontal); w.resizeDocks({d3}, {230}, Qt::Vertical);
    if (app.arguments().contains("--shot")) {
        QImage img(960, 540, QImage::Format_RGB32);
        { QPainter q(&img); QLinearGradient g(0, 0, 960, 540); g.setColorAt(0, "#1a1f4a"); g.setColorAt(1, "#d2603a"); q.fillRect(img.rect(), g);
          q.setBrush(Qt::white); q.drawEllipse(330, 130, 280, 280); }
        for (auto &f : effects.keys()) { L = {Layer{"test", img}}; now = 1; R->error.clear();
            QImage a = R->frame(); L[0].fx << Fx{f, {}}; QImage b = R->frame();
            fprintf(stderr, "%s %s %s\n", qPrintable(f), R->error.isEmpty() ? (a == b ? "nochange" : "ok") : "FAIL", qPrintable(R->error.left(160))); }
        L.clear(); add("/tmp/v.mp4"); d1->show(); L[0].fx << Fx{"capcut-ocean.xml", {}}; rebuild();
        auto key = [&] { for (auto *x : bar->actions()) if (x->text() == "Play / Pause") x->trigger(); };
        QTimer::singleShot(300, &w, key);
        QTimer::singleShot(2300, &w, [&] {
            fprintf(stderr, "played to %.2f, cached %d\n", now, int(cache.size()));
            QMouseEvent down(QEvent::MouseButtonPress, QPointF(tl->X(1.0), 10), QPointF(), Qt::LeftButton, Qt::LeftButton, Qt::NoModifier);
            QApplication::sendEvent(tl, &down);
            QMouseEvent up(QEvent::MouseButtonRelease, QPointF(tl->X(1.0), 10), QPointF(), Qt::LeftButton, Qt::NoButton, Qt::NoModifier);
            QApplication::sendEvent(tl, &up); });
        QTimer::singleShot(3300, &w, [&] { fprintf(stderr, "after scrub %.2f playing=%d\n", now, int(timer.isActive())); w.grab().save("/tmp/shot.png"); app.quit(); });
    }
    return app.exec();
}
