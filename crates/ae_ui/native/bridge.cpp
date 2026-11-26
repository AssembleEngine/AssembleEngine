// RmlUi owns the retained layout and mesh cache. Rust owns the font atlas
// and receives ordered triangle lists with window-space scissor rectangles.
#include <RmlUi/Core.h>

#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string_view>
#include <tuple>

struct UiVertex {
    float position[4];
    float uv[2];
    uint32_t color;
    uint32_t msdf;
};
static_assert(sizeof(UiVertex) == 32 && sizeof(int) == 4);

extern "C" {
void ae_ui_triangles(void*, const UiVertex*, size_t, const int*);
void ae_ui_font_metrics(void*, const char*, int, int, bool, float*);
int ae_ui_layout(void*, const char*, int, int, bool, const char*, size_t, const char*,
    int, bool, float, uint32_t, Rml::Mesh*, float, float, uint32_t);
}

namespace {
constexpr Rml::TextureHandle msdf_texture = 1;

uint32_t pack(Rml::ColourbPremultiplied color) {
    return uint32_t(color.red) | (uint32_t(color.green) << 8) |
        (uint32_t(color.blue) << 16) | (uint32_t(color.alpha) << 24);
}

class Renderer final : public Rml::RenderInterface {
public:
    explicit Renderer(void* state) : state(state) {}

    Rml::CompiledGeometryHandle CompileGeometry(Rml::Span<const Rml::Vertex> vertices, Rml::Span<const int> indices) override {
        // RmlUi guarantees both spans remain valid until ReleaseGeometry.
        return reinterpret_cast<Rml::CompiledGeometryHandle>(new Geometry{vertices, indices});
    }

    void RenderGeometry(Rml::CompiledGeometryHandle geometry, Rml::Vector2f offset, Rml::TextureHandle texture) override {
        const auto& mesh = *reinterpret_cast<const Geometry*>(geometry);
        triangles.clear();
        triangles.reserve(mesh.indices.size());
        for (int index : mesh.indices) {
            const auto& vertex = mesh.vertices[index];
            const auto point = vertex.position + offset;
            const auto p = transform * Rml::Vector4f(point.x, point.y, 0, 1);
            triangles.push_back({{p.x, p.y, p.z, p.w}, {vertex.tex_coord.x, vertex.tex_coord.y},
                pack(vertex.colour), uint32_t(texture == msdf_texture)});
        }
        const int clip[] = {region.Left(), region.Top(), region.Right(), region.Bottom()};
        ae_ui_triangles(state, triangles.data(), triangles.size(), scissor ? clip : nullptr);
    }

    void ReleaseGeometry(Rml::CompiledGeometryHandle geometry) override {
        delete reinterpret_cast<const Geometry*>(geometry);
    }

    // The initial backend handles solid meshes and the engine's font atlas.
    Rml::TextureHandle LoadTexture(Rml::Vector2i&, const Rml::String&) override { return 0; }
    Rml::TextureHandle GenerateTexture(Rml::Span<const Rml::byte>, Rml::Vector2i) override { return 0; }
    void ReleaseTexture(Rml::TextureHandle) override {}
    void EnableScissorRegion(bool enable) override { scissor = enable; }
    void SetScissorRegion(Rml::Rectanglei next) override { region = next; }
    void SetTransform(const Rml::Matrix4f* next) override { transform = next ? *next : Rml::Matrix4f::Identity(); }

private:
    struct Geometry {
        Rml::Span<const Rml::Vertex> vertices;
        Rml::Span<const int> indices;
    };
    void* state;
    Rml::Rectanglei region{};
    bool scissor = false;
    Rml::Matrix4f transform = Rml::Matrix4f::Identity();
    Rml::Vector<UiVertex> triangles;
};

class Fonts final : public Rml::FontEngineInterface {
public:
    explicit Fonts(void* state) : state(state), atlas([](const Rml::CallbackTextureInterface& texture) {
        // Mesh UVs are atlas texels, so existing RmlUi meshes survive atlas growth.
        texture.SetTextureHandle(msdf_texture, {1, 1});
        return true;
    }) {}

    Rml::FontFaceHandle GetFontFaceHandle(const Rml::String& family, Rml::Style::FontStyle style,
        Rml::Style::FontWeight weight, int size) override {
        if (size <= 0)
            return 0;
        auto [it, inserted] = faces.try_emplace({family, int(weight), style == Rml::Style::FontStyle::Italic, size});
        if (inserted) {
            auto& [name, numeric_weight, italic, pixels] = it->first;
            auto& face = it->second;
            face.key = &it->first;
            float m[6]{};
            ae_ui_font_metrics(state, name.c_str(), pixels, numeric_weight, italic, m);
            face.metrics = {pixels, m[0], m[1], m[2], m[3], m[4], m[5], true};
        }
        return reinterpret_cast<Rml::FontFaceHandle>(&it->second);
    }

    const Rml::FontMetrics& GetFontMetrics(Rml::FontFaceHandle handle) override { return face(handle).metrics; }
    void Shutdown() override { atlas = {}; }
    void ReleaseFontResources() override { faces.clear(); }

    int GetStringWidth(Rml::FontFaceHandle handle, Rml::StringView text, const Rml::TextShapingContext& context,
        Rml::Character prior) override {
        return layout(handle, text, context, uint32_t(prior), nullptr, {}, 0);
    }

    int GenerateString(Rml::RenderManager& manager, Rml::FontFaceHandle handle, Rml::FontEffectsHandle,
        Rml::StringView text, Rml::Vector2f position, Rml::ColourbPremultiplied color, float,
        const Rml::TextShapingContext& context, Rml::TexturedMeshList& meshes) override {
        if (text.empty())
            return 0;
        if (meshes.empty()) {
            meshes.resize(1);
            meshes[0].texture = atlas.GetTexture(manager);
        }
        return layout(handle, text, context, 0, &meshes[0].mesh, position, pack(color));
    }

private:
    using Key = std::tuple<Rml::String, int, bool, int>;
    struct Face {
        const Key* key;
        Rml::FontMetrics metrics;
    };

    static const Face& face(Rml::FontFaceHandle handle) { return *reinterpret_cast<const Face*>(handle); }

    int layout(Rml::FontFaceHandle handle, Rml::StringView text, const Rml::TextShapingContext& context,
        uint32_t prior, Rml::Mesh* mesh, Rml::Vector2f position, uint32_t color) {
        const auto& [family, weight, italic, size] = *face(handle).key;
        const int direction = context.text_direction == Rml::Style::Direction::Ltr ? 1 :
            (context.text_direction == Rml::Style::Direction::Rtl ? -1 : 0);
        return ae_ui_layout(state, family.c_str(), size, weight, italic, text.begin(), text.size(),
            context.language.c_str(), direction, context.font_kerning != Rml::Style::FontKerning::None,
            context.letter_spacing, prior, mesh, position.x, position.y, color);
    }

    void* state;
    std::map<Key, Face> faces;
    Rml::CallbackTextureSource atlas;
};

class EmbeddedFiles final : public Rml::FileInterface {
public:
    Rml::FileHandle Open(const Rml::String&) override { return 0; }
    void Close(Rml::FileHandle) override {}
    size_t Read(void*, size_t, Rml::FileHandle) override { return 0; }
    bool Seek(Rml::FileHandle, long, int) override { return false; }
    size_t Tell(Rml::FileHandle) override { return 0; }
};

class Clock final : public Rml::SystemInterface {
    using Time = std::chrono::steady_clock;
    Time::time_point start = Time::now();

    double GetElapsedTime() override { return std::chrono::duration<double>(Time::now() - start).count(); }
};

class Clicks final : public Rml::EventListener {
public:
    uint64_t action = 0;

    void ProcessEvent(Rml::Event& event) override {
        for (auto* element = event.GetTargetElement(); element; element = element->GetParentNode()) {
            if (!element->HasAttribute("data-widget-action"))
                continue;
            const auto text = element->GetAttribute<Rml::String>("data-widget-action", {});
            const auto result = std::from_chars(text.data(), text.data() + text.size(), action);
            if (result.ec == std::errc{} && result.ptr == text.data() + text.size() && action)
                event.StopPropagation();
            else
                action = 0;
            return;
        }
    }
};

struct Ui {
    explicit Ui(void* state) : renderer(state), fonts(state) {}
    ~Ui() {
        if (initialized)
            Rml::Shutdown();
        Rml::SetFontEngineInterface(nullptr);
        Rml::SetRenderInterface(nullptr);
        Rml::SetSystemInterface(nullptr);
        Rml::SetFileInterface(nullptr);
    }

    Renderer renderer;
    Fonts fonts;
    EmbeddedFiles files;
    Clock clock;
    Clicks clicks;
    Rml::Context* context = nullptr;
    Rml::ElementDocument* document = nullptr;
    Rml::DataModelHandle model;
    std::map<Rml::String, Rml::String> fields;
    bool initialized = false;
};
} // namespace

extern "C" {
void* ae_ui_create(void* state, const char* const* fields, size_t count) noexcept {
    auto ui = std::make_unique<Ui>(state);
    Rml::SetRenderInterface(&ui->renderer);
    Rml::SetFontEngineInterface(&ui->fonts);
    Rml::SetFileInterface(&ui->files);
    Rml::SetSystemInterface(&ui->clock);
    if (!Rml::Initialise())
        return nullptr;
    ui->initialized = true;
    ui->context = Rml::CreateContext("main", {1, 1});
    if (!ui->context)
        return nullptr;
    ui->context->AddEventListener("click", &ui->clicks);
    auto model = ui->context->CreateDataModel("hud");
    if (!model)
        return nullptr;
    for (size_t i = 0; i < count; ++i) {
        auto [it, inserted] = ui->fields.try_emplace(fields[i]);
        if (!inserted || !model.BindFunc(it->first, [value = &it->second](Rml::Variant& out) { out = *value; }))
            return nullptr;
    }
    ui->model = model.GetModelHandle();
    return ui.release();
}

bool ae_ui_load(Ui* ui, const char* rml, size_t len) noexcept {
    if (auto* document = ui->context->LoadDocumentFromMemory(Rml::String(rml, len))) {
        if (ui->document)
            ui->document->Close();
        ui->document = document;
        document->Show();
        return true;
    }
    return false;
}

bool ae_ui_set(Ui* ui, const char* field, const char* value, size_t len) noexcept {
    auto it = ui->fields.find(field);
    if (it == ui->fields.end())
        return false;
    std::string_view text(value, len);
    if (it->second != text) {
        it->second = text;
        ui->model.DirtyVariable(it->first);
    }
    return true;
}

bool ae_ui_render(Ui* ui, int width, int height) noexcept {
    ui->context->SetDimensions({width, height});
    return ui->context->Update() && ui->context->Render();
}

bool ae_ui_pointer(Ui* ui, int x, int y) noexcept {
    auto* before = ui->context->GetHoverElement();
    if (x < 0 || y < 0)
        ui->context->ProcessMouseLeave();
    else
        ui->context->ProcessMouseMove(x, y, 0);
    return before != ui->context->GetHoverElement();
}

uint64_t ae_ui_click(Ui* ui, int x, int y) noexcept {
    ui->clicks.action = 0;
    ui->context->ProcessMouseMove(x, y, 0);
    ui->context->ProcessMouseButtonDown(0, 0);
    ui->context->ProcessMouseButtonUp(0, 0);
    return ui->clicks.action;
}

void ae_ui_invalidate_fonts() noexcept { Rml::ReleaseFontResources(); }

void ae_ui_destroy(Ui* ui) noexcept { delete ui; }

void ae_ui_add_quad(Rml::Mesh* mesh, const float* bounds, const float* uv, uint32_t color) noexcept {
    const Rml::ColourbPremultiplied rgba(color & 255, (color >> 8) & 255, (color >> 16) & 255, color >> 24);
    const int start = int(mesh->vertices.size());
    mesh->vertices.insert(mesh->vertices.end(), {
        {{bounds[0], bounds[1]}, rgba, {uv[0], uv[1]}},
        {{bounds[2], bounds[1]}, rgba, {uv[2], uv[1]}},
        {{bounds[2], bounds[3]}, rgba, {uv[2], uv[3]}},
        {{bounds[0], bounds[3]}, rgba, {uv[0], uv[3]}},
    });
    mesh->indices.insert(mesh->indices.end(), {start, start + 1, start + 2, start, start + 2, start + 3});
}
}
