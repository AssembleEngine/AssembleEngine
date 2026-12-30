// RmlUi owns the retained layout and mesh cache. Rust owns the font atlas,
// the images, the package files, the data model values and the event queue.
// Rust receives ordered triangle lists with window-space scissor rectangles,
// each either painting (with its texture and clip-mask test) or writing the
// clip mask.
#include <RmlUi/Core.h>

#include <chrono>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

struct UiVertex {
    float position[4];
    float uv[2];
    uint32_t color;
    uint32_t pad;
};
static_assert(sizeof(UiVertex) == 32 && sizeof(int) == 4);

// A model scalar crossing the C ABI. The string is borrowed for the call.
struct UiScalar {
    uint32_t tag; // 0 none, 1 bool, 2 int, 3 float, 4 string
    int64_t integer;
    double number;
    const char* text;
    size_t len;
};

extern "C" {
void ae_ui_triangles(void*, const UiVertex*, size_t, const int*, uint64_t, int, int);
uint64_t ae_ui_texture_load(void*, const uint8_t*, size_t, int*, int*);
uint64_t ae_ui_texture_missing(void*);
uint64_t ae_ui_texture_generate(void*, const uint8_t*, size_t, int, int);
void ae_ui_texture_release(void*, uint64_t);
void ae_ui_font_metrics(void*, const char*, int, int, bool, float*);
int ae_ui_layout(void*, const char*, int, int, bool, const char*, size_t, const char*,
    int, bool, float, uint32_t, Rml::Mesh*, float, float, uint32_t);
bool ae_ui_file_load(void*, const char*, size_t, const uint8_t**, size_t*, uint64_t*);
void ae_ui_file_release(void*, uint64_t);
int ae_ui_node_kind(void*);
bool ae_ui_node_get(void*, UiScalar*);
bool ae_ui_node_set(void*, void*, const UiScalar*);
int ae_ui_node_size(void*);
void* ae_ui_node_child(void*, const char*, size_t, int);
void ae_ui_event_begin(void*, uint32_t, uint32_t, const char*, size_t);
void ae_ui_event_arg(void*, const UiScalar*);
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
        emit(geometry, offset, texture, paint, mask ? mask_value : 0);
    }

    void ReleaseGeometry(Rml::CompiledGeometryHandle geometry) override {
        delete reinterpret_cast<const Geometry*>(geometry);
    }

    // Package images go through the file interface, so the same path and
    // size rules apply as to documents; Rust decodes them. A failed load
    // returns a handle nothing draws: RmlUi never retries a 0, but it
    // forgets a handle on ReleaseTextures, so a reload reads the file again.
    Rml::TextureHandle LoadTexture(Rml::Vector2i& dimensions, const Rml::String& source) override {
        dimensions = {0, 0};
        auto* files = Rml::GetFileInterface();
        const Rml::FileHandle file = files->Open(source);
        if (!file)
            return Rml::TextureHandle(ae_ui_texture_missing(state));
        std::vector<uint8_t> bytes(files->Length(file));
        const size_t read = files->Read(bytes.data(), bytes.size(), file);
        files->Close(file);
        if (read != bytes.size())
            return Rml::TextureHandle(ae_ui_texture_missing(state));
        int width = 0, height = 0;
        const uint64_t handle = ae_ui_texture_load(state, bytes.data(), bytes.size(), &width, &height);
        dimensions = {width, height};
        return Rml::TextureHandle(handle);
    }
    Rml::TextureHandle GenerateTexture(Rml::Span<const Rml::byte> source, Rml::Vector2i dimensions) override {
        return Rml::TextureHandle(ae_ui_texture_generate(state, source.data(), source.size(), dimensions.x, dimensions.y));
    }
    void ReleaseTexture(Rml::TextureHandle texture) override { ae_ui_texture_release(state, uint64_t(texture)); }
    void EnableScissorRegion(bool enable) override { scissor = enable; }
    void SetScissorRegion(Rml::Rectanglei next) override { region = next; }
    void SetTransform(const Rml::Matrix4f* next) override { transform = next ? *next : Rml::Matrix4f::Identity(); }

    // The clip mask is a stencil counter, as in RmlUi's GL3 backend: Set and
    // SetInverse start it over at 1 inside the mask, each Intersect raises
    // the value inside both, and painting tests for the current value.
    void EnableClipMask(bool enable) override { mask = enable; }
    void RenderToClipMask(Rml::ClipMaskOperation operation, Rml::CompiledGeometryHandle geometry,
        Rml::Vector2f offset) override {
        int op = mask_set;
        switch (operation) {
        case Rml::ClipMaskOperation::Set:
            mask_value = 1;
            break;
        case Rml::ClipMaskOperation::SetInverse:
            op = mask_set_inverse;
            mask_value = 1;
            break;
        case Rml::ClipMaskOperation::Intersect:
            op = mask_intersect;
            mask_value = std::min(mask_value + 1, 255);
            break;
        }
        emit(geometry, offset, 0, op, 0);
    }

private:
    struct Geometry {
        Rml::Span<const Rml::Vertex> vertices;
        Rml::Span<const int> indices;
    };
    // `ae_ui_triangles`' operations.
    static constexpr int paint = 0, mask_set = 1, mask_set_inverse = 2, mask_intersect = 3;

    void emit(Rml::CompiledGeometryHandle geometry, Rml::Vector2f offset, Rml::TextureHandle texture, int op,
        int test) {
        const auto& mesh = *reinterpret_cast<const Geometry*>(geometry);
        triangles.clear();
        triangles.reserve(mesh.indices.size());
        for (int index : mesh.indices) {
            const auto& vertex = mesh.vertices[index];
            const auto point = vertex.position + offset;
            const auto p = transform * Rml::Vector4f(point.x, point.y, 0, 1);
            triangles.push_back({{p.x, p.y, p.z, p.w}, {vertex.tex_coord.x, vertex.tex_coord.y},
                pack(vertex.colour), 0});
        }
        const int clip[] = {region.Left(), region.Top(), region.Right(), region.Bottom()};
        // A mask is its geometry's area, whatever the scissor: RmlUi sets one for
        // a box whose scissor is empty (a row scrolled out of sight), and does
        // not set it again for the next box with the same mask.
        const bool cut = scissor && op == paint;
        ae_ui_triangles(state, triangles.data(), triangles.size(), cut ? clip : nullptr, uint64_t(texture), op, test);
    }

    void* state;
    Rml::Rectanglei region{};
    bool scissor = false;
    bool mask = false;
    int mask_value = 0;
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

class PackageFiles final : public Rml::FileInterface {
public:
    explicit PackageFiles(void* files) : files(files) {}

    Rml::FileHandle Open(const Rml::String& path) override {
        auto file = std::make_unique<File>();
        if (!ae_ui_file_load(files, path.data(), path.size(), &file->data, &file->size, &file->handle))
            return 0;
        return reinterpret_cast<Rml::FileHandle>(file.release());
    }

    void Close(Rml::FileHandle handle) override {
        auto* file = reinterpret_cast<File*>(handle);
        ae_ui_file_release(files, file->handle);
        delete file;
    }

    size_t Read(void* buffer, size_t size, Rml::FileHandle handle) override {
        auto& file = *reinterpret_cast<File*>(handle);
        size = std::min(size, file.size - file.position);
        std::memcpy(buffer, file.data + file.position, size);
        file.position += size;
        return size;
    }

    bool Seek(Rml::FileHandle handle, long offset, int origin) override {
        auto& file = *reinterpret_cast<File*>(handle);
        long base = origin == SEEK_SET ? 0 : origin == SEEK_CUR ? long(file.position) : long(file.size);
        long next = base + offset;
        if (next < 0 || size_t(next) > file.size)
            return false;
        file.position = size_t(next);
        return true;
    }

    size_t Tell(Rml::FileHandle handle) override { return reinterpret_cast<File*>(handle)->position; }

    size_t Length(Rml::FileHandle handle) override { return reinterpret_cast<File*>(handle)->size; }

private:
    struct File {
        const uint8_t* data = nullptr;
        size_t size = 0;
        size_t position = 0;
        uint64_t handle = 0;
    };
    void* files;
};

class System final : public Rml::SystemInterface {
    using Time = std::chrono::steady_clock;
    Time::time_point start = Time::now();

    double GetElapsedTime() override { return std::chrono::duration<double>(Time::now() - start).count(); }

    bool LogMessage(Rml::Log::Type type, const Rml::String& message) override {
        if (type <= Rml::Log::LT_WARNING)
            std::fprintf(stderr, "RmlUi %s: %s\n", type == Rml::Log::LT_WARNING ? "warning" : "error", message.c_str());
        return true;
    }
};

UiScalar scalar(const Rml::Variant& value, Rml::String& text) {
    UiScalar out{};
    switch (value.GetType()) {
    case Rml::Variant::NONE:
        break;
    case Rml::Variant::BOOL:
        out.tag = 1;
        out.integer = value.Get<bool>();
        break;
    case Rml::Variant::BYTE:
    case Rml::Variant::CHAR:
    case Rml::Variant::INT:
    case Rml::Variant::INT64:
    case Rml::Variant::UINT:
    case Rml::Variant::UINT64:
        out.tag = 2;
        out.integer = value.Get<int64_t>();
        break;
    case Rml::Variant::FLOAT:
    case Rml::Variant::DOUBLE:
        out.tag = 3;
        out.number = value.Get<double>();
        break;
    default:
        out.tag = 4;
        text = value.Get<Rml::String>();
        out.text = text.data();
        out.len = text.size();
        break;
    }
    return out;
}

// One definition per variable shape. Pointers are Rust model nodes, which
// RmlUi resolves from the bound top-level variable on every access.
class Node final : public Rml::VariableDefinition {
public:
    Node(Rml::DataVariableType type, void* inbox, const Node* shapes) :
        VariableDefinition(type), inbox(inbox), shapes(shapes) {}

    bool Get(void* node, Rml::Variant& variant) override {
        UiScalar value{};
        if (!ae_ui_node_get(node, &value))
            return false;
        switch (value.tag) {
        case 1: variant = value.integer != 0; break;
        case 2: variant = value.integer; break;
        case 3: variant = value.number; break;
        case 4: variant = Rml::String(value.text, value.len); break;
        default: return false;
        }
        return true;
    }

    bool Set(void* node, const Rml::Variant& variant) override {
        Rml::String text;
        const UiScalar value = scalar(variant, text);
        return ae_ui_node_set(inbox, node, &value);
    }

    int Size(void* node) override { return ae_ui_node_size(node); }

    Rml::DataVariable Child(void* node, const Rml::DataAddressEntry& address) override {
        void* child = ae_ui_node_child(node, address.name.data(), address.name.size(), address.index);
        if (!child)
            return {};
        return {const_cast<Node*>(&shapes[ae_ui_node_kind(child)]), child};
    }

private:
    void* inbox;
    const Node* shapes;
};

struct Shapes {
    explicit Shapes(void* inbox) :
        nodes{{Rml::DataVariableType::Scalar, inbox, nodes}, {Rml::DataVariableType::Array, inbox, nodes},
            {Rml::DataVariableType::Struct, inbox, nodes}} {}
    Node nodes[3];
};

// RmlUi's one runtime and what its contexts share: the renderer, the fonts
// and the package's files.
struct Runtime {
    Runtime(void* state, void* files) : renderer(state), fonts(state), files(files) {}
    ~Runtime() {
        if (initialized)
            Rml::Shutdown();
        Rml::SetFontEngineInterface(nullptr);
        Rml::SetRenderInterface(nullptr);
        Rml::SetSystemInterface(nullptr);
        Rml::SetFileInterface(nullptr);
    }

    Renderer renderer;
    Fonts fonts;
    PackageFiles files;
    System system;
    uint32_t contexts = 0;
    bool initialized = false;
};

// One context of the runtime: its documents and data models are its own.
struct Ui {
    explicit Ui(void* inbox) : shapes(inbox), inbox(inbox) {}

    Shapes shapes;
    void* inbox;
    Rml::Context* context = nullptr;
    std::map<Rml::String, Rml::ElementDocument*> documents;
    std::vector<std::pair<Rml::String, Rml::DataModelConstructor>> models;
};
} // namespace

extern "C" {
void* ae_ui_runtime_create(void* state, void* files) noexcept {
    auto runtime = std::make_unique<Runtime>(state, files);
    Rml::SetRenderInterface(&runtime->renderer);
    Rml::SetFontEngineInterface(&runtime->fonts);
    Rml::SetFileInterface(&runtime->files);
    Rml::SetSystemInterface(&runtime->system);
    if (!Rml::Initialise())
        return nullptr;
    runtime->initialized = true;
    return runtime.release();
}

// After every context of it.
void ae_ui_runtime_destroy(Runtime* runtime) noexcept { delete runtime; }

void* ae_ui_create(Runtime* runtime, void* inbox) noexcept {
    auto ui = std::make_unique<Ui>(inbox);
    // A name of its own, never used again.
    ui->context = Rml::CreateContext("ui" + std::to_string(runtime->contexts++), {1, 1});
    if (!ui->context)
        return nullptr;
    // The UI redraws on change, not every frame, so a smooth scroll would
    // stop part way.
    ui->context->SetDefaultScrollBehavior(Rml::ScrollBehavior::Instant, 1.0f);
    return ui.release();
}

uint32_t ae_ui_model_create(Ui* ui, const char* name) noexcept {
    auto model = ui->context->CreateDataModel(name);
    if (!model)
        return UINT32_MAX;
    ui->models.emplace_back(name, model);
    return uint32_t(ui->models.size() - 1);
}

bool ae_ui_model_bind(Ui* ui, uint32_t model, const char* field, void* node) noexcept {
    auto& shape = ui->shapes.nodes[ae_ui_node_kind(node)];
    return ui->models.at(model).second.BindCustomDataVariable(field, Rml::DataVariable(&shape, node));
}

bool ae_ui_model_event(Ui* ui, uint32_t model, const char* name, uint32_t event) noexcept {
    void* inbox = ui->inbox;
    return ui->models.at(model).second.BindEventCallback(name,
        [inbox, model, event](Rml::DataModelHandle, Rml::Event& raised, const Rml::VariantList& args) {
            Rml::String url;
            if (auto* target = raised.GetTargetElement())
                if (auto* document = target->GetOwnerDocument())
                    url = document->GetSourceURL();
            ae_ui_event_begin(inbox, model, event, url.data(), url.size());
            for (const auto& arg : args) {
                Rml::String text;
                const UiScalar value = scalar(arg, text);
                ae_ui_event_arg(inbox, &value);
            }
        });
}

void ae_ui_model_dirty(Ui* ui, uint32_t model, const char* field) noexcept {
    ui->models.at(model).second.GetModelHandle().DirtyVariable(field);
}

// Close every document before its models: elements hold data views that
// point into the models until the context releases them in Update().
void ae_ui_reset(Ui* ui) noexcept {
    for (auto& [path, document] : ui->documents)
        document->Close();
    ui->documents.clear();
    ui->context->Update();
    for (auto& [name, model] : ui->models)
        ui->context->RemoveDataModel(name);
    ui->models.clear();
    ui->context->SetDensityIndependentPixelRatio(1.0f);
    Rml::Factory::ClearStyleSheetCache();
    Rml::Factory::ClearTemplateCache();
    // File textures stay cached by path until released, so an edited image
    // would keep its old pixels; no document is open to use them.
    Rml::ReleaseTextures();
}

// Load every open document again from fresh style sheets and templates,
// each shown or hidden as before and stacked as before (a click pulls a
// document to the front). The data models stay, so the new documents bind
// the current values. If one fails to load, the new ones are closed and
// the open documents stay.
bool ae_ui_reload(Ui* ui) noexcept {
    // The context's documents, back to front; LoadDocument appends.
    std::vector<Rml::String> order;
    for (int i = 0; i < ui->context->GetNumDocuments(); ++i)
        for (const auto& [path, document] : ui->documents)
            if (document == ui->context->GetDocument(i))
                order.push_back(path);
    Rml::Factory::ClearStyleSheetCache();
    Rml::Factory::ClearTemplateCache();
    std::vector<Rml::ElementDocument*> fresh;
    for (const auto& path : order) {
        auto* document = ui->context->LoadDocument(path);
        if (!document) {
            for (auto* loaded : fresh)
                loaded->Close();
            ui->context->Update();
            return false;
        }
        fresh.push_back(document);
    }
    if (auto* focus = ui->context->GetFocusElement())
        focus->Blur();
    for (size_t i = 0; i < order.size(); ++i) {
        auto& open = ui->documents.at(order[i]);
        // Show and Hide set the local property at once; IsVisible follows
        // only at the next update.
        const auto* shown = open->GetLocalProperty(Rml::PropertyId::Visibility);
        const bool visible = shown && shown->Get<int>() == int(Rml::Style::Visibility::Visible);
        open->Close();
        open = fresh[i];
        // Without focus, Show leaves the stacking alone.
        if (visible)
            open->Show(Rml::ModalFlag::None, Rml::FocusFlag::None);
    }
    ui->context->Update();
    // File textures stay cached by path until released, so an edited image
    // would keep its old pixels.
    Rml::ReleaseTextures();
    return true;
}

// 0 open, 1 close, 2 show, 3 hide.
bool ae_ui_document(Ui* ui, int op, const char* path, size_t len) noexcept {
    const Rml::String key(path, len);
    auto it = ui->documents.find(key);
    if (op == 0) {
        if (it != ui->documents.end())
            return false;
        auto* document = ui->context->LoadDocument(key);
        if (!document)
            return false;
        ui->documents.emplace(key, document);
        document->Show();
        return true;
    }
    if (it == ui->documents.end())
        return false;
    // A hidden or closed document's text field must not keep the keyboard.
    auto* focus = ui->context->GetFocusElement();
    if (op != 2 && focus && focus->GetOwnerDocument() == it->second)
        focus->Blur();
    if (op == 1) {
        it->second->Close();
        ui->documents.erase(it);
    } else if (op == 2) {
        it->second->Show();
    } else {
        it->second->Hide();
    }
    return true;
}

// The pixels of a `dp`. Returns whether that changed.
bool ae_ui_scale(Ui* ui, float pixels) noexcept {
    if (ui->context->GetDensityIndependentPixelRatio() == pixels)
        return false;
    ui->context->SetDensityIndependentPixelRatio(pixels);
    return true;
}

bool ae_ui_render(Ui* ui, int width, int height) noexcept {
    ui->context->SetDimensions({width, height});
    return ui->context->Update() && ui->context->Render();
}

// Returns true when the hover element changed, so styles may change.
bool ae_ui_pointer(Ui* ui, int x, int y, int modifiers) noexcept {
    auto* before = ui->context->GetHoverElement();
    if (x < 0 || y < 0)
        ui->context->ProcessMouseLeave();
    else
        ui->context->ProcessMouseMove(x, y, modifiers);
    return before != ui->context->GetHoverElement();
}

// A button press or release at the pointer. A press returns true when an
// element under the pointer took it (RmlUi's own interaction test: a hovered
// element other than the root, so `pointer-events: none` passes through).
bool ae_ui_button(Ui* ui, int button, bool down, int modifiers) noexcept {
    if (down)
        return !ui->context->ProcessMouseButtonDown(button, modifiers);
    ui->context->ProcessMouseButtonUp(button, modifiers);
    return false;
}

// An element other than the root is under the pointer, so it would take a
// press or the wheel.
bool ae_ui_hovering(Ui* ui) noexcept { return ui->context->IsMouseInteracting(); }

// Wheel steps at the pointer, in RmlUi's direction (positive y scrolls
// down). Returns true when the pointer is over an element, which takes it.
bool ae_ui_wheel(Ui* ui, float dx, float dy, int modifiers) noexcept {
    const bool over = ui->context->IsMouseInteracting();
    ui->context->ProcessMouseWheel(Rml::Vector2f(dx, dy), modifiers);
    return over;
}

// Whether the focused element takes typing: a text field or text area.
bool ae_ui_text_focus(Ui* ui) noexcept {
    auto* focus = ui->context->GetFocusElement();
    if (!focus)
        return false;
    const auto& tag = focus->GetTagName();
    if (tag == "textarea")
        return true;
    if (tag != "input")
        return false;
    const auto type = focus->GetAttribute<Rml::String>("type", "text");
    return type == "text" || type == "password";
}

// A key press or release, to the focused element (or the root). Enter also
// types a newline, as in RmlUi's SDL backend; a field of one line is done with
// then, and lets go of the keyboard.
void ae_ui_key(Ui* ui, int key, bool down, int modifiers) noexcept {
    const auto id = Rml::Input::KeyIdentifier(key);
    if (!down) {
        ui->context->ProcessKeyUp(id, modifiers);
        return;
    }
    ui->context->ProcessKeyDown(id, modifiers);
    if (id == Rml::Input::KI_RETURN || id == Rml::Input::KI_NUMPADENTER) {
        ui->context->ProcessTextInput('\n');
        auto* focus = ui->context->GetFocusElement();
        if (focus && focus->GetTagName() == "input" && ae_ui_text_focus(ui))
            focus->Blur();
    }
}

void ae_ui_text(Ui* ui, const char* text, size_t len) noexcept {
    ui->context->ProcessTextInput(Rml::String(text, len));
}

void ae_ui_blur(Ui* ui) noexcept {
    if (auto* focus = ui->context->GetFocusElement())
        focus->Blur();
}

// The border box of an element in an open document, in window pixels.
bool ae_ui_element_rect(Ui* ui, const char* path, size_t len, const char* id, float* out) noexcept {
    auto it = ui->documents.find(Rml::String(path, len));
    if (it == ui->documents.end())
        return false;
    auto* element = it->second->GetElementById(id);
    if (!element)
        return false;
    const auto offset = element->GetAbsoluteOffset(Rml::BoxArea::Border);
    const auto size = element->GetBox().GetSize(Rml::BoxArea::Border);
    out[0] = offset.x;
    out[1] = offset.y;
    out[2] = size.x;
    out[3] = size.y;
    return true;
}

void ae_ui_invalidate_fonts() noexcept { Rml::ReleaseFontResources(); }

void ae_ui_destroy(Ui* ui) noexcept {
    ae_ui_reset(ui);
    Rml::RemoveContext(ui->context->GetName());
    delete ui;
}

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
