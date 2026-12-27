# USearch's own checks, behind the settings the shared checks read.

settings(
    shared_sha256 = "8e8298b7509586725835b62c43c46aef4c13a4cbfe1938dc0e2af66836010c3e",
    project_name = "USearch",
    project_namespace = "unum::usearch",
    project_include_prefix = "usearch",
    sibling_projects = ["numkong", "stringzilla", "forkunion", "smashtable", "ucall", "ustore", "uform"],
    abbreviations_refused = ["hi", "lo", "bot", "acc", "accum", "tmp", "temp", "res", "bcast", "ext", "idx", "cnt", "buf", "len", "str", "val", "obj", "elem", "iter"],
    # Words a member access may repeat beyond the shared idioms, such as a symmetric link `rival->rival`.
    self_repeat_words_kept = [],
    # Words no library C or C++ name carries as a whole snake_case word; the Vocabulary table in CONTRIBUTING.md
    # names the word that replaces each.
    identifier_words_refused = ["landing", "landed", "lander", "join", "seat", "deal", "pool", "home", "plane", "dirty", "met", "seen"],
    # Hand-over words no name carries in any language, split at camelCase too: say who owns a thing and until when.
    ownership_words_refused = ["lent", "lend", "lends", "lending", "lender", "borrow", "borrowed", "borrows", "borrowing", "loan", "loans", "loaned", "lease", "leases", "leased"],
    # Names no library record member carries, trailing underscore stripped: say what it holds and when.
    member_names_refused = ["bits", "current", "state", "data", "flags", "tmp", "scratch", "bitset", "buffer"],
    # Names the word lists above let pass beyond the third-party ones below: exact spellings, or ending in `*` for a prefix.
    identifier_words_exempt = ["seen_k", "usearch_geospatial_relation_seen_k", "borrow", "borrow_mut", "borrow_raw", "Borrow", "BorrowMut", "Borrowed", "BorrowedFd", "BorrowedHandle"],
    # Patterns that start the names of the third-party APIs the code calls, as `nk_` or `cu[A-Z]`: no vocabulary check
    # judges such a name, nor a member of a value declared with its type.
    third_party_identifier_prefixes = ["vec_", "Py", "std::", "fmt::", "nk_", "nk::", "NUMKONG_", "sz_", "sz::", "STRINGZILLA_", "fu_",
                                       "fu::", "FORKUNION_", "st::", "SMASHTABLE_", "CU(_|[a-z]|DA_)", "cu[A-Z]", "cuda::", "hip[A-Z]", "yyjson_",
                                       "spdk_", "io_uring_"],
    # The static objects that predate the hardening rules: the GPU driver tables each process loads once.
    static_objects_kept = ["gpu_runtime_t", "linux_spdk_process_t"],
    width_free_directories = ["include/usearch/utilities", "include/usearch/basic"],
    rustfmt_command = "cargo +stable fmt",
    std_collections_baseline_paths = [],
    # Uppercase non-cache CMake names this project publishes, and the third-party and toolchain inputs it sets.
    cmake_published_variables = ["USEARCH_PUNNED_LIBRARIES", "USEARCH_PUNNED_OBJECTS"],
    cmake_third_party_variables = ["YYJSON_INSTALL", "FMT_MODULE", "THREADS_PREFER_PTHREAD_FLAG", "WASI_SDK_PATH", "WASI_SDK_PREFIX", "EMSCRIPTEN_SYSTEM_PROCESSOR", "CPACK_ARCHIVE_COMPONENT_INSTALL", "CPACK_COMPONENT_INCLUDE_TOPLEVEL_DIRECTORY", "CPACK_COMPONENTS_ALL", "CPACK_GENERATOR", "CPACK_PACKAGE_NAME", "CPACK_STRIP_FILES"],
    codegen_macro_prefix = "",
    # Its macro prefix, the headers that alone read the compiler's platform predefines, and the predefines beyond
    # the operating systems and compilers that its identity also answers.
    macro_prefix = "USEARCH",
    identity_headers = ["c/usearch/types.h"],
    platform_predefines_refused = [],
    # The helpers that replace `std::min` and `std::max`, which spell no name `<windows.h>` takes as a macro.
    minmax_helpers = "min_of or max_of from utilities/types.hpp",
    # The one header whose helpers may call the device bit intrinsics, empty where the project has no device code.
    device_bit_helpers_path = "include/usearch/utilities/vram_nvidia_device.cuh",
    # The libraries this one builds on, as an alternation of their macro prefixes, whose `_ARCH_` flags and GPU
    # generation targets belong to their own builds.
    library_macro_prefixes = ["NUMKONG", "STRINGZILLA"],
    # What a rejected owning container or string gives way to here.
    owning_replacements = "st::vector or sz::string_t with their status verbs",
    # The short namespace alias a harness may declare, beside the full namespace and the include prefix.
    project_namespace_alias = "us",
    # The test files that are harness and own stdout, as shell patterns.
    stdout_harness_paths = ["test/harness.hpp", "test/main.cpp", "test/dense_vram.cpp", "test/dense/vram_nvidia.cpp", "test/dense/vram_amd.hip", "test/dense/vram_apple.cpp"],
    # The directories whose C and C++ sources the three gates and the nesting limit judge.
    gated_source_directories = ["include", "src", "src_stub"],
    # Test and bench units waived to include a private header or source, each explained under CONTRIBUTING's
    # "Private Surface Waivers"; adding one is a decision for review, so it lands with the include it waives.
    private_surface_tests = ["bench/dense/ram_metric.cpp", "bench/dense/ram_metric_numkong.cpp", "test/dense/ram_indexes.hpp", "test/dense/vram_amd.hpp", "test/dense/vram_attend_nvidia_bf16.cu", "test/dense/vram_nvidia.hpp", "test/placement.cpp", "test/sequence/vram_index.cpp", "test/shapes/vram_index.cpp"],
    # The Python test files that are scaffolding, the only ones that may skip from inside a function.
    python_test_scaffolding_paths = ["test/conftest.py", "test/base.py"],
    # The GPU vendors whose `<PREFIX>_ARCH_<VENDOR>_` switches one unit may carry together, empty without GPU code.
    gpu_vendor_switches = ["CUDA", "ROCM", "METAL"],
    # Whether the Shared Bindings checks, which only the engines with SDK bindings carry, judge this repository.
    shared_bindings = True,
    # Shared checks this repository narrows or never runs: the zig and mojo formatters its own tree checks replace,
    # and the void-cast and TSDoc checks it re-registers below for the inputs their rules were written for.
    replaced_checks = ["zig_fmt_clean", "mojo_format_clean", "void_discards", "tsdoc_tag_syntax"],
    # A Go doc line indented by a tab after its `//` opens a fenced code block, which the prose checks skip.
    go_doc_fences_are_code = True,
    # The files a `Release: vX.Y.Z` commit must carry the version in, checked site by site by commit-msg.
    release_sites = [
        {"kind": "equals", "path": "VERSION", "text": "{version}"},
        {"kind": "stamped", "path": "package.json", "text": "  \"version\": \"{version}\",", "prefix": "  \"version\": \""},
        {"kind": "stamped", "path": "Cargo.toml", "text": "version = \"{version}\"", "prefix": "version = \""},
        {"kind": "stamped", "path": "pixi.toml", "text": "version = \"{version}\"", "prefix": "version = \""},
        {"kind": "stamped", "path": "mojo/pixi.toml", "text": "version = \"{version}\"", "prefix": "version = \""},
        {"kind": "line", "path": "build.zig.zon", "text": "    .version = \"{version}\","},
        {"kind": "contains", "path": "java/README.md", "text": "def usearchVersion = '{version}'"},
        {"kind": "contains", "path": "java/README.md", "text": "implementation name: 'usearch', version: '{version}',"},
        {"kind": "contains", "path": "csharp/nuget/nuget-package.props", "text": "'$(Version)' == ''\">{version}</Version>"},
        {"kind": "contains", "path": "Package.swift", "text": "/releases/download/v{version}\""},
        {"kind": "line", "path": "c/usearch/types.h", "text": "#define USEARCH_VERSION_MAJOR {major}", "label": "c/usearch/types.h:MAJOR"},
        {"kind": "line", "path": "c/usearch/types.h", "text": "#define USEARCH_VERSION_MINOR {minor}", "label": "c/usearch/types.h:MINOR"},
        {"kind": "line", "path": "c/usearch/types.h", "text": "#define USEARCH_VERSION_PATCH {patch}", "label": "c/usearch/types.h:PATCH"},
    ],
    # Paths no check judges: the selftest carries one violation per check by design, and the vendored
    # `c/<lib>/arrow_abi.h` and `python/dlpack.h` are Arrow's and DLPack's own text, kept verbatim.
    judging_exempt = [".githooks/selftest", ".githooks/*.star", "c/*/arrow_abi.h", "python/dlpack.h"],
)

# region USearch Rules

# The JavaScript and Python glue compiles as C11, where `[[maybe_unused]]` needs C23.
check("void_discards", paths = C_SOURCES, exclude = ["javascript/*.c", "python/*.c"], view = "code", **VOID_DISCARDS)
example(rejects = "void_discards", path = "c/probe.c", text = source_file("c/probe.c", "static void probe(int value) { (void)value; }\n"))
example(accepts = "void_discards", path = "explorer/probe.js", text = source_file("explorer/probe.js", r"""/**
 *  Counts the nodes.
 *  @param {number} count - How many nodes to count.
 *  @returns {number} The counted nodes.
 */
export function probe(count) {
    return count;
}
"""))

# JSDoc braces its types, which TSDoc forbids; only TypeScript is judged by TSDoc.
check("tsdoc_tag_syntax", paths = ["*.ts", "*.mts"], view = "raw", **TSDOC_TAG_SYNTAX)
example(rejects = "tsdoc_tag_syntax", path = "explorer/probe.ts", text = source_file("explorer/probe.ts", r"""/**
 *  Counts the nodes.
 *  @param {number} count - How many nodes to count.
 */
export function probe(count: number): number {
    return count;
}
"""))
example(accepts = "tsdoc_tag_syntax", path = "golang/probe.go",
        text = source_file("golang/probe.go", r"""// Probe counts the nodes in one pass over the whole index and returns them to the caller
// without taking any locks.
//
//	counted := index.WithEveryNode.AndEveryEdge.AndEveryTombstone.ButNeverTheDeletedOnes.CountedInOnePass.Total
func Probe() {}
"""))

C_FAMILY_SOURCES = ["*.c", "*.h", "*.hpp", "*.cpp", "*.cc", "*.cu", "*.cuh", "*.hip", "*.metal"]
CPP_SOURCES = ["*.hpp", "*.cpp", "*.cc", "*.cu", "*.cuh", "*.hip", "*.metal"]
LIBRARY_SURFACE = ["c/usearch/*.h", "cpp/usearch/*.hpp", "include/*.hpp", "include/*.cuh", "include/*.hip", "src/*.cpp", "src/*.cuh", "src/*.hip"]
ENGINE_HEADERS = within(["include"], [".h", ".hpp", ".cuh", ".hip", ".metal"])
ENGINES_AND_SOURCES = ENGINE_HEADERS + ["src/*.hpp", "src/*.cpp", "src/*.cuh", "src/*.hip"]
NOTE_LINE = r"^\s*(//|/\*|\*( |/|$))"
NOTE_OR_DIRECTIVE_LINE = r"^\s*(#|//|/\*|\*( |/|$))"
QUOTED_STRING = r"\"([^\"\\]|\\.)*\""

def _hit_texts(c, keys, scope = "file"):
    """Each line the keys hit, once and in order, as `[line, text]`."""
    texts = []
    for hit in c.hits(keys, scope = scope):
        if not texts or texts[-1][0] != hit.line:
            texts.append([hit.line, hit.text])
    return texts

def _core_files(t):
    """The dependency-free core: the RAM tier's two headers and the utilities they include, transitively."""
    closure = ["include/usearch/basic/ram_index.hpp", "include/usearch/basic/ram_indexes.hpp"]
    frontier = list(closure)
    for _ in range(10000):
        if not frontier:
            break
        named = []
        for path in frontier:
            text = t.read("worktree", path)
            if text == None:
                continue
            for line in text.split("\n"):
                if not re.search(r"#\s*include\s*\"usearch/utilities/", line):
                    continue
                supplier = re.match(r"^.*\"(usearch/utilities/[^\"]*)\".*$", line)
                entry = "include/" + supplier.group(1) if supplier else line
                if not entry in named:
                    named.append(entry)
        fresh = []
        for entry in sorted(named):
            for supplier in entry.split():
                if not supplier in closure:
                    closure.append(supplier)
                    fresh.append(supplier)
        frontier = fresh
    return closure

fact("dependency_free_core_files", _core_files)

def _dependency_free_core(c):
    if not c.path() in c.fact("dependency_free_core_files"):
        return []
    verdicts = []
    foreign = c.hits("foreign")
    if foreign:
        verdicts.append(c.deny(foreign, "%s lives in the dependency-free core, basic/ and its utilities/ suppliers, but includes\n" % c.path() +
                                         "            a sibling or third-party library; standard and OS headers only:"))
    quoted = [hit for hit in c.hits("quoted") if not c.has("own", hit.line)]
    if quoted:
        verdicts.append(c.deny(quoted, "%s lives in the dependency-free core, basic/ and its utilities/ suppliers, but quotes\n" % c.path() +
                                        "            a header outside those two directories:"))
    return verdicts

check("dependency_free_core", _dependency_free_core, view = "raw", patterns = {
    "foreign": r"#\s*include\s*<(numkong|forkunion|stringzilla|smashtable|yyjson|fmt|benchmark|cuda|thrust|cub)[/.>]",
    "quoted": r"#\s*include\s*\"",
    "own": r"\"usearch/((utilities|basic)/|types\.h\")",
})
example(rejects = "dependency_free_core", path = "include/usearch/basic/ram_index.hpp",
        text = source_file("include/usearch/basic/ram_index.hpp", "#include <numkong/types.hpp>\n"))
example(accepts = "dependency_free_core", path = "include/usearch/basic/ram_index.hpp",
        text = source_file("include/usearch/basic/ram_index.hpp", "#include <cstdint>\n"))

IDS_MISCASED = r"(^|[^A-Za-z0-9_.:])(id|ids|Id|Ids)([^A-Za-z0-9_(]|$)"

def _without_quoted_spans(text):
    text = re.sub("`[^`]*`", "", text)
    text = re.sub("\"[^\"]*\"", "", text)
    return text.replace("->", " _arrow_")

def _ids_capitalized(c):
    miscased = []
    code = False
    for number, text in _hit_texts(c, ["marker", "id"], "added"):
        line = re.sub(r"https?://[^\s]*", "", text)
        if re.search("@end(code|verbatim)", line):
            code = False
            continue
        if re.search("@(code|verbatim)", line):
            code = True
            continue
        if code or not (re.match(r"\s*(//|/\*|\*)", line) or "//" in line):
            continue
        comment = line if re.match(r"\s*(//|/\*|\*)", line) else line[line.find("//"):]
        if re.search(IDS_MISCASED, re.sub(r"@(p|c|a|ref|param|tparam)\s+[A-Za-z_][A-Za-z0-9_]*", "", _without_quoted_spans(comment))):
            miscased.append(number)
    if not miscased:
        return []
    return [c.deny(miscased, "%s writes id or ids in a comment; the abbreviation is ID, plural IDs:" % c.path())]

check("ids_capitalized", _ids_capitalized, paths = C_FAMILY_SOURCES + ["*.rs", "*.go", "*.swift", "*.ts", "*.js"], view = "raw",
      unless = ["marker"], patterns = {"marker": "@(end)?(code|verbatim)", "id": "(id|Id)"})
example(rejects = "ids_capitalized", path = "include/usearch/probe.h",
        text = source_file("include/usearch/probe.h", r"""/** Reads the node id once. */
int probe(void);
"""))
example(accepts = "ids_capitalized", path = "include/usearch/probe.h",
        text = source_file("include/usearch/probe.h", r"""/** Reads the node ID once, as @c node_id spells it. */
int probe(int node_id);
"""))

def _ids_capitalized_prose(c):
    miscased = []
    fenced = False
    for number, line in _hit_texts(c, ["fence", "id"], "added"):
        if c.has("fence", number):
            fenced = not fenced
        elif not fenced and not re.match("(    |\t)", line) and re.search(IDS_MISCASED, _without_quoted_spans(re.sub(r"https?://[^\s]*", "", line))):
            miscased.append(number)
    if not miscased:
        return []
    return [c.deny(miscased, "%s writes id or ids; the abbreviation is ID, plural IDs:" % c.path())]

check("ids_capitalized_prose", _ids_capitalized_prose, paths = ["*.md"], view = "raw", unless = ["fence"],
      patterns = {"fence": r"^\s*```", "id": "(id|Id)"})
example(rejects = "ids_capitalized_prose", path = "docs/probe.md", text = "Each node carries an id.\n")
example(accepts = "ids_capitalized_prose", path = "docs/probe.md", text = "Each node carries an ID, read through `node.id`.\n")

PLANE_WORD = r"(^|[^A-Za-z0-9-])[Pp]lanes?([^A-Za-z0-9-]|$)"

def _flat_storage_wording(c):
    numbers = added_hit_lines(c, ["plane"])
    raw = c.lines()
    planes = [number for number, line in zip(numbers, without_external_names(c, numbers, [raw[number - 1] for number in numbers]))
              if re.search(PLANE_WORD, line)]
    if not planes:
        return []
    return [c.deny(planes, "%s calls device row storage a plane; write flat matrix or flat column:" % c.path())]

check("flat_storage_wording", _flat_storage_wording, paths = ["*vram*", "*.cu", "*.cuh", "*.hip", "*.metal"], view = "raw",
      patterns = {"plane": PLANE_WORD})
example(rejects = "flat_storage_wording", path = "src/probe_kernels.cuh",
        text = source_file("src/probe_kernels.cuh", r"""/** Walks one plane of the matrix. */
void probe();
"""))
example(accepts = "flat_storage_wording", path = "src/probe_kernels.cuh",
        text = source_file("src/probe_kernels.cuh", r"""/** Walks one flat matrix, never a hyperplane. */
void probe();
"""))
example(accepts = "flat_storage_wording", path = "src/probe_kernels.cuh",
        text = source_file("src/probe_kernels.cuh", "inline std::size_t probe(std::size_t keys) { return keys * nk_attention_raw_plane_k; }\n"))

def _blank_line_runs(c):
    if not c.added():
        return []
    runs = []
    fence = False
    previous = 0
    for line in c.hit_lines(["fence", "blank"]):
        if c.has("fence", line):
            fence = not fence
        elif not fence:
            if line == previous + 1:
                runs.append("%d: consecutive blank lines" % line)
            previous = line
    if not runs:
        return []
    return [c.deny(runs, "%s separates paragraphs with more than one blank line; Markdown needs exactly one:" % c.path())]

check("blank_line_runs", _blank_line_runs, paths = ["*.md"], view = "raw", when = "always",
      patterns = {"fence": "^(```|~~~)", "blank": r"^\s*$"})
example(rejects = "blank_line_runs", path = "docs/probe.md", text = r"""First paragraph.


Second paragraph.
""")
example(accepts = "blank_line_runs", path = "docs/probe.md", text = r"""First paragraph.

```sh
echo one


echo two
```
""")

def _region_lengths(c):
    if not c.added():
        return []
    short = []
    opened = {}
    name = {}
    depth = 0
    for hit in c.hits(["open", "close"], scope = "file"):
        if c.has("open", hit.line):
            depth += 1
            opened[depth] = hit.line
            name[depth] = hit.text
        elif depth:
            if hit.line - opened.get(depth, 0) - 1 < 30:
                short.append("line %d: %s" % (opened.get(depth, 0), name.get(depth, "")))
            depth -= 1
    if not short:
        return []
    return [c.deny(short, "%s has a #pragma region shorter than 30 lines; fold it into its neighbour:" % c.path())]

check("region_lengths", _region_lengths, paths = C_FAMILY_SOURCES, view = "raw", when = "always",
      patterns = {"open": r"^\s*#pragma\s+region", "close": r"^\s*#pragma\s+endregion"})
example(rejects = "region_lengths", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""#pragma region Probes

inline int probe() { return 0; }

#pragma endregion Probes
"""))
example(accepts = "region_lengths", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""/** Folds into its neighbour rather than opening a region of its own. */
inline int probe() { return 0; }
"""))

def _index_children(t):
    """Each directory of the index, `.` for the root, with the directories right under it."""
    children = {}
    for path in t.files("index"):
        parts = path.split("/")
        for depth in range(len(parts) - 1):
            directory = "/".join(parts[:depth]) if depth else "."
            if not directory in children:
                children[directory] = []
            if not parts[depth] in children[directory]:
                children[directory].append(parts[depth])
    return children

fact("index_children", _index_children)

def _namespace_directories(c):
    if not c.added():
        return []
    path = c.path()
    directory = path[:path.rfind("/")] if "/" in path else "."
    allowed = " unum usearch ashvardanian numkong stringzilla forkunion smashtable "
    for name in directory.replace("/", " ").split():
        allowed += name + " " + name[name.rfind("_") + 1:] + " "
    for name in c.fact("index_children").get(directory, []):
        allowed += name + " "
    modality = ""
    if path.startswith("include/usearch/") and "/" in path[len("include/usearch/"):]:
        modality = path[len("include/usearch/"):].split("/")[0]
    misplaced = []
    for hit in c.hits("namespace", scope = "file"):
        number = hit.line
        opened = re.sub(r"\s*\{.*", "", re.sub(r"^\s*namespace\s*", "", hit.text, 1), 1)
        if opened == "":
            misplaced.append("line %d: a nameless namespace" % number)
            continue
        if modality != "":
            if opened == "unum::usearch::" + modality:
                continue
            if opened in ["unum::usearch", "ashvardanian", "numkong", "stringzilla", "forkunion", "smashtable"] and path == "include/usearch/utilities/types.hpp":
                continue
            misplaced.append("line %d: namespace %s, not unum::usearch::%s" % (number, opened, modality))
            continue
        for name in opened.replace(":", " ").split():
            if not (" " + name + " ") in allowed:
                misplaced.append("line %d: namespace %s" % (number, name))
    if not misplaced:
        return []
    return [c.deny(misplaced, "%s opens a namespace no directory backs; use the directory's namespace, and `static` for file-local helpers:" % c.path())]

check("namespace_directories", _namespace_directories, paths = C_FAMILY_SOURCES, view = "raw", when = "always",
      patterns = {"namespace": r"^\s*namespace(\s+[A-Za-z_][A-Za-z0-9_:]*)?\s*\{"})
example(rejects = "namespace_directories", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""namespace stub {
inline int probe() { return 0; }
} // namespace stub
"""))
example(accepts = "namespace_directories", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""namespace unum::usearch {
inline int probe() { return 0; }
} // namespace unum::usearch
"""))

def _rust_modules(c):
    if not c.added():
        return []
    inline = []
    testing = 0
    for number, line in _hit_texts(c, ["test", "path", "module"]):
        if c.has("test", number):
            testing = number
            continue
        if c.has("path", number):
            inline.append("line %d: #[path] remap" % number)
        if c.has("module", number):
            name = re.sub(r"\s*\{.*", "", re.sub(r".*mod\s+", "", line, 1), 1)
            if not (name == "tests" and testing == number - 1):
                inline.append("line %d: inline mod %s" % (number, name))
    if not inline:
        return []
    return [c.deny(inline, "%s declares a module no file backs; move its items to the file root or into their own file:" % c.path())]

check("rust_modules", _rust_modules, paths = ["*.rs"], view = "raw", when = "always", patterns = {
    "test": r"^\s*#\[cfg\(test\)\]",
    "path": r"^\s*#\[path\s*=",
    "module": r"^\s*(pub(\([a-z]+\))?\s+)?mod\s+[A-Za-z_][A-Za-z0-9_]*\s*\{",
})
example(rejects = "rust_modules", path = "rust/probe.rs", text = source_file("rust/probe.rs", "mod probe {}\n"))
example(accepts = "rust_modules", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""pub fn probe() {}

#[cfg(test)]
mod tests {}
"""))

def _verb_field_order(c):
    if not c.added():
        return []
    misordered = []
    commenting = False
    opened = 0
    names = [""]
    types = [""]
    output = [False]
    for number, line in _hit_texts(c, "structure"):
        line = re.sub(r"/\*.*\*/", "", line, 1)
        if "/*" in line:
            commenting = True
        if commenting:
            if "*/" in line:
                commenting = False
            continue
        if re.match(r"typedef struct usearch_[a-z0-9_]+_t \{", line):
            opened = number
            names = [""]
            types = [""]
            output = [False]
            continue
        if opened and re.match(r"\} usearch_[a-z0-9_]+_t;", line):
            fields = line.split()
            name = re.sub(";$", "", fields[1] if len(fields) > 1 else "", 1)
            count = len(names) - 1
            arena = 0
            for field in range(1, count + 1):
                if names[field] == "arena" and types[field] == "usearch_arena_t":
                    arena = field
            if arena:
                block = arena
                for _ in range(arena):
                    if not (block > 1 and output[block - 1]):
                        break
                    block -= 1
                for field in range(1, count + 1):
                    if output[field] and field < block:
                        misordered.append("line %d: %s.%s lands apart from the outputs before arena" % (opened, name, names[field]))
                    if field > arena and (output[field] or names[field] == "scalar"):
                        misordered.append("line %d: %s.%s follows arena" % (opened, name, names[field]))
                    if field < arena and names[field].startswith("outputs_"):
                        misordered.append("line %d: %s.%s precedes arena" % (opened, name, names[field]))
            opened = 0
            continue
        if opened and re.search(r";\s*$", line):
            text = re.sub(r"^\s+", "", re.sub(r";\s*$", "", line, 1), 1)
            field_name = re.sub(r".*[\s*]", "", text, 1)
            field_type = re.sub(r"[\s*]+$", "", re.sub(r"[A-Za-z0-9_]+$", "", text, 1), 1)
            pointer = re.search(r"\*\s*[A-Za-z0-9_]+$", text) != None
            names.append(field_name)
            types.append(field_type)
            output.append(pointer and (field_type.endswith("_view_t") or field_type == "size_t" or
                                       re.search(r"\*\*\s*[A-Za-z0-9_]+$", text) != None))
    if not misordered:
        return []
    return [c.deny(misordered, "%s orders a verb's fields out of reads, writes, arena, knobs and observers:" % c.path())]

# A line that opens or closes a comment or a verb, or ends a field, is all the walk reads.
check("verb_field_order", _verb_field_order, paths = ["c/usearch/*.h"], view = "raw", when = "always",
      patterns = {"structure": r"/\*|\*/|^typedef struct usearch_[a-z0-9_]+_t \{|^\} usearch_[a-z0-9_]+_t;|;\s*$"})
example(rejects = "verb_field_order", path = "c/usearch/probe.h",
        text = source_file("c/usearch/probe.h", r"""typedef struct usearch_probe_t {
    usearch_arena_t arena;
    usearch_f32_view_t *results;
} usearch_probe_t;
"""))
example(accepts = "verb_field_order", path = "c/usearch/probe.h",
        text = source_file("c/usearch/probe.h", r"""typedef struct usearch_probe_t {
    usearch_f32_view_t *results;
    usearch_arena_t arena;
} usearch_probe_t;
"""))

check("substring_assertions", paths = ["*.py", "*.pyi", "*.rs"], view = "raw", patterns = {
    "fragment": r"pytest\.raises\([^)]*match=|[\"'] in (repr|str)\(|(repr|str)\([^)]*\)\.(startswith|endswith)\(|\.to_string\(\)\.(contains|starts_with|ends_with)\(|\.message\.(contains|starts_with|ends_with)\(",
}, message = "{path} asserts on a fragment of a repr or a message; compare the whole value, its fields, or the exception:")
example(rejects = "substring_assertions", path = "python/probe.py", text = source_file("python/probe.py", r"""import pytest


def probe():
    raise ValueError("bad")


def test_probe():
    with pytest.raises(ValueError, match="bad"):
        probe()
"""))
example(accepts = "substring_assertions", path = "python/probe.py", text = source_file("python/probe.py", r"""import pytest


def probe():
    raise ValueError("bad")


def test_probe():
    with pytest.raises(ValueError):
        probe()
"""))

BACKEND_FILES = ["serial", "westmere", "goldmont", "haswell", "skylake", "icelake", "neon", "neonaes", "neonsha", "sve", "sve2",
                 "sve2aes", "cuda", "kepler", "hopper", "blackwell", "rocm", "cdna", "lasx", "powervsx", "rvv", "rvvcrypto", "v128",
                 "v128relaxed"]

def _copydoc_in_backend(c):
    base = c.path()[c.path().rfind("/") + 1:]
    if not any([base.startswith(backend + ".") for backend in BACKEND_FILES]):
        return []
    return [c.deny(c.hits("copydoc"), "%s is a backend file carrying @copydoc; document the declaration in the family header,\n" % c.path() +
                           "            and leave this one a note on what this backend does differently, or nothing:")]

check("copydoc_in_backend", _copydoc_in_backend, paths = C_FAMILY_SOURCES, view = "raw", patterns = {"copydoc": "@copydoc"})
example(rejects = "copydoc_in_backend", path = "include/usearch/dense/haswell.hpp",
        text = source_file("include/usearch/dense/haswell.hpp", r"""/** @copydoc probe */
inline int probe() { return 0; }
"""))
example(accepts = "copydoc_in_backend", path = "include/usearch/dense/haswell.hpp",
        text = source_file("include/usearch/dense/haswell.hpp", r"""/** Reads eight lanes per step, where the serial backend reads one. */
inline int probe() { return 0; }
"""))

check("doxygen_in_line_comments", paths = C_FAMILY_SOURCES, view = "raw", patterns = {
    "comment": r"(^|[^:])//[^/!]",
    "tag": r"//[^/!].*\s@(brief|param|tparam|returns?|ref|see|note|c|p|b)\b",
}, message = "{path} uses a Doxygen command in a // comment, which Doxygen never parses; quote code in backticks:")
example(rejects = "doxygen_in_line_comments", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""inline int probe(int count) {
    // Reads @p count entries.
    return count;
}
"""))
example(accepts = "doxygen_in_line_comments", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""inline int probe(int count) {
    // Reads `count` entries.
    return count;
}
"""))

check("doxygen_trailers", paths = C_FAMILY_SOURCES, view = "raw", patterns = {"trailer": "//!"},
      message = "{path} documents with a //! trailer; write /** ... */ above a member, or // after a statement:")
example(rejects = "doxygen_trailers", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "constexpr int probe_value = 0; //! The value.\n"))
example(accepts = "doxygen_trailers", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "constexpr int probe_value = 0; // Read by every call.\n"))

check("qualified_namespace", paths = CPP_SOURCES, view = "raw", unless = ["note", "declaration", "specialization"], patterns = {
    "spelled": "unum::usearch::",
    "note": r"^\s*(\*|//|/\*)",
    "declaration": r"namespace [a-z_]+ = unum::usearch(::[a-z_]+)*;|(using )?namespace unum::usearch(::[a-z_]+)*( \{|;)$|^\} // namespace unum::usearch",
    "specialization": r"struct (std|fmt)::[A-Za-z_]+<([^<>]*, *)?unum::usearch::|using type = typename unum::usearch::|operator\(\)\(unum::usearch::",
}, message = "{path} spells unum::usearch:: in full; the name is already in scope through an alias like `us`,\n" +
             "            a `using` directive, or the enclosing namespace; only std::hash<unum::usearch::utilities::uuid128_t> earns it:")
example(rejects = "qualified_namespace", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline int probe(unum::usearch::utilities::uuid128_t key) { return 0; }\n"))
example(accepts = "qualified_namespace", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""namespace util = unum::usearch::utilities;
inline int probe(util::uuid128_t key) { return 0; }
"""))

OPENED_NAMESPACE = r"(^|[^A-Za-z0-9_])namespace(\s+[A-Za-z_][A-Za-z0-9_:]*)?\s*\{"

def _opened_namespace(text):
    """The name an `OPENED_NAMESPACE` match opens, `<anonymous>` for none."""
    name = re.sub(r"\s*\{$", "", re.sub(r"^.*namespace\s*", "", text, 1), 1)
    return "<anonymous>" if name == "" else name

def _top_level_namespaces(lines):
    """The namespaces a C++ source opens at file scope as `[line, name]`, past comments, literals and directives."""
    opened = []
    continued = False
    state = ""
    depth = 0
    for number, line in enumerate(lines, 1):
        if continued:
            continued = line.endswith("\\")
            continue
        code = ""
        length = len(line)
        skip = False
        for position in range(length):
            if skip:
                skip = False
                continue
            character = line[position]
            pair = line[position:position + 2]
            if state == "block":
                if pair == "*/":
                    state = ""
                    skip = True
                continue
            if state != "":
                if character == "\\":
                    skip = True
                elif character == state:
                    state = ""
                continue
            if pair == "//":
                break
            if pair == "/*":
                state = "block"
                skip = True
                continue
            if character == "\"" or character == "'":
                state = character
                continue
            code += character
        if state != "block":
            state = ""
        if re.match(r"\s*#", code):
            continued = line.endswith("\\")
            continue
        if depth == 0:
            found = re.search(OPENED_NAMESPACE, code)
            if found:
                opened.append([number, _opened_namespace(found.group(0))])
        depth += code.count("{") - code.count("}")
    return opened

def _namespace_reopened(c):
    if not c.added():
        return []
    # A name the comment-blanked lines open only once, the lexer below can never see reopened.
    names = [_opened_namespace(hit.text[hit.start:hit.end]) for hit in c.hits("namespace", scope = "file")]
    if not [name for index, name in enumerate(names) if name in names[:index]]:
        return []
    lines = c.lines()
    namespaces = _top_level_namespaces(lines)
    if not namespaces:
        return []
    seen = []
    reopening = {}
    for number, name in namespaces:
        if name in seen:
            reopening[number] = name
        seen.append(name)
    reopened = []
    for line in sorted(reopening.keys()):
        name = reopening[line]
        foreign = False
        gap = line - 1
        for _ in range(line):
            if not (gap > 0 and lines[gap - 1] != "} // namespace " + name):
                break
            if re.match(r"struct (fmt|std)::[a-z_]+<", lines[gap - 1]):
                foreign = True
            gap -= 1
        if not foreign:
            reopened.append("%s:%d: reopens namespace %s" % (c.path(), line, name))
    if not reopened:
        return []
    last = reopened[-1]
    return [c.deny(reopened, "%s reopens namespace %s; keep includes in the preamble and open each namespace once:" %
                             (c.path(), last[last.rfind("namespace ") + len("namespace "):]))]

TESTS_AND_BENCHMARKS = within(["test", "bench"], [".hpp", ".cpp", ".cuh", ".cu", ".hip"])

check("namespace_reopened", _namespace_reopened, paths = TESTS_AND_BENCHMARKS, view = "code", when = "always",
      patterns = {"namespace": OPENED_NAMESPACE})
example(rejects = "namespace_reopened", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""namespace unum::usearch::test {
int first;
} // namespace unum::usearch::test

namespace unum::usearch::test {
int second;
} // namespace unum::usearch::test
"""))
example(accepts = "namespace_reopened", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""namespace unum::usearch::test {
int first;
int second;
} // namespace unum::usearch::test
"""))

def _layer_includes(c):
    path = c.path()
    own = path.removeprefix("include/usearch/").split("/")[0]
    layered = "[a-z_]+/"
    if path.startswith("include/usearch/utilities/") or path.startswith("tools/"):
        allowed = "utilities/"
    elif path.startswith("include/usearch/basic/") or path.startswith("include/usearch/dense/"):
        allowed = "(utilities|%s)/" % own
    elif path.startswith("include/usearch/sequence/") or path.startswith("include/usearch/shapes/") or path.startswith("include/usearch/geospatial/"):
        allowed = "(utilities|basic|%s)/" % own
        layered = "([a-z_]+/|[a-z_]+_index\\.h\")"
    else:
        return []
    reaching = [hit for hit in c.hits("include", scope = "file") if c.added() and
                re.match("\\s*#\\s*(include|embed)\\s*\"usearch/" + layered, hit.text) and not re.search("\"usearch/" + allowed, hit.text)]
    if not reaching:
        return []
    return [c.deny(reaching, "%s reaches past its layer; see Layers in CONTRIBUTING.md:" % c.path())]

check("layer_includes", _layer_includes, paths = ["include/usearch/*", "tools/*"], view = "raw", when = "always",
      patterns = {"include": r"^\s*#\s*(include|embed)\s*\"usearch/"})
example(rejects = "layer_includes", path = "include/usearch/utilities/probe.hpp",
        text = source_file("include/usearch/utilities/probe.hpp", "#include \"usearch/dense/types.hpp\"\n"))
example(accepts = "layer_includes", path = "include/usearch/utilities/probe.hpp",
        text = source_file("include/usearch/utilities/probe.hpp", "#include \"usearch/utilities/types.hpp\"\n"))
example(rejects = "layer_includes", path = "include/usearch/dense/probe.hpp",
        text = source_file("include/usearch/dense/probe.hpp", "#include \"usearch/basic/ram_index.hpp\"\n"))
example(rejects = "layer_includes", path = "include/usearch/sequence/probe.hpp",
        text = source_file("include/usearch/sequence/probe.hpp", "#include \"usearch/dense/types.hpp\"\n"))
example(rejects = "layer_includes", path = "include/usearch/sequence/probe.hpp",
        text = source_file("include/usearch/sequence/probe.hpp", "#include \"usearch/sequence_index.h\"\n"))
example(accepts = "layer_includes", path = "include/usearch/sequence/probe.hpp",
        text = source_file("include/usearch/sequence/probe.hpp", r"""#include "usearch/utilities/types.hpp"
#include "usearch/basic/ram_index.hpp"
"""))
example(rejects = "layer_includes", path = "tools/probe.hpp",
        text = source_file("tools/probe.hpp", "#include \"usearch/dense/ram_index.hpp\"\n"))
example(accepts = "layer_includes", path = "tools/probe.hpp",
        text = source_file("tools/probe.hpp", r"""#include "usearch/utilities/blocking_files.hpp"
#include "usearch/utilities/safegraphs_format.hpp"
"""))

check("spelled_byte_spans", paths = CPP_SOURCES, view = "raw", unless = ["alias"], patterns = {
    "span": r"std::span<(std::byte|byte_t)( const)?>",
    "alias": r"using bytes_(span|view)_t =",
}, message = "{path} spells out a byte span; use bytes_span_t / bytes_view_t from types.hpp:")
example(rejects = "spelled_byte_spans", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline void probe(std::span<std::byte> bytes);\n"))
example(accepts = "spelled_byte_spans", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline void probe(bytes_span_t bytes);\n"))

check("unsigned_char_bytes", paths = within(["include", "src", "test"], [".hpp", ".cpp", ".cc", ".cu", ".cuh", ".hip"]),
      view = "code", unless = ["numkong", "layout"], patterns = {
    "spelled": r"\bunsigned\s+char\b",
    "numkong": r"^[ \t]*[A-Za-z_][\w.]*\.\w+ = (reinterpret|static)_cast<unsigned char( const)?\*>\([^;\n]*\);[ \t]*$|" +
               r"\bnk_\w+\([^;\n]*(reinterpret|static)_cast<unsigned char( const)?\*>",
    # Foreign layouts keep the spelling: AltiVec's byte vectors and the fixed byte arrays of OS and driver records.
    "layout": r"__vector unsigned char|\bunsigned char( const)? \w+\[",
}, message = "{path} spells unsigned char; address bytes as byte_t, casting to NumKong's unsigned char only where\n" +
             "            an nk_* argument field or call takes it:")
example(rejects = "unsigned_char_bytes", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline unsigned char const* probe(unsigned char const* row, std::size_t offset) { return row + offset; }\n"))
example(accepts = "unsigned_char_bytes", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""inline void probe(nk_cast_arguments_t& cast, byte_t const* from, byte_t* to) {
    cast.from = reinterpret_cast<unsigned char const*>(from);
    cast.to = reinterpret_cast<unsigned char*>(to);
}
inline void probe(nk_cast_plan_t const& plan, byte_t* to) { nk_cast_vectors_serial_(&plan, reinterpret_cast<unsigned char*>(to)); }
"""))

check("chevron_launches", paths = LIBRARY_SURFACE, view = "code", patterns = {"chevron": "<<<"},
      message = "{path} launches a kernel with <<<>>>; call cuda_launch from utilities/vram_nvidia_device.hpp, which returns\n" +
                "            the launch's status_t:")
example(rejects = "chevron_launches", path = "src/probe.cuh",
        text = source_file("src/probe.cuh", "inline void probe() { probe_kernel<<<1, 32>>>(); }\n"))
example(accepts = "chevron_launches", path = "src/probe.cuh",
        text = source_file("src/probe.cuh", "inline status_t probe() { return cuda_launch(probe_kernel, 1, 32); }\n"))

check("trailing_returns", paths = C_FAMILY_SOURCES, view = "raw", unless = ["lambda"], patterns = {
    "arrow": r"^\s*((static|inline|constexpr|friend)\s+)*auto\s+[A-Za-z_].*->\s|^\s*->\s",
    "lambda": r"\[[^\]]*\]\s*\(|requires|concept",
}, message = "{path} declares a trailing return type; write `status_t insert(key_t key)`,\n" +
             "            not `auto insert(key_t key) -> status_t`:")
example(rejects = "trailing_returns", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "auto probe(int key) -> int;\n"))
example(accepts = "trailing_returns", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""int probe(int key);
inline int twice(int key) { return [](int value) -> int { return value * 2; }(key); }
"""))

check("redundant_nodiscard", paths = CPP_SOURCES, view = "raw", unless = ["record"], patterns = {
    "nodiscard": r"\[\[nodiscard\]\]\s+((static|inline|constexpr|virtual)\s+)*(status_t|expected<)",
    "record": "struct|enum",
}, message = "{path} repeats [[nodiscard]] on a status_t/expected signature; both types are\n" +
             "            marked [[nodiscard]] themselves, so drop the annotation:")
example(rejects = "redundant_nodiscard", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "[[nodiscard]] status_t probe();\n"))
example(accepts = "redundant_nodiscard", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "[[nodiscard]] int probe();\n"))

check("hand_ceils", paths = C_FAMILY_SOURCES, view = "raw", unless = ["helper"], patterns = {
    "ceil": r"\([^()]+\+[^()]+-\s*1\s*\)\s*/",
    "helper": "divide_round_up|round_up_to_multiple",
}, message = "{path} hand-rolls a ceiling division; write divide_round_up(value, divisor) from usearch/utilities/types.hpp:")
example(rejects = "hand_ceils", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline int probe(int count) { return (count + 16 - 1) / 16; }\n"))
example(accepts = "hand_ceils", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline std::size_t probe(std::size_t count) { return divide_round_up(count, 16); }\n"))

check("c_limit_macros", paths = CPP_SOURCES, view = "prose", unless = ["note"], patterns = {
    "macro": r"\b(INFINITY|NAN|HUGE_VALF?|SIZE_MAX|PTRDIFF_(MAX|MIN)|U?INT(8|16|32|64)?_(MAX|MIN)|U?L?LONG_(MAX|MIN)|(FLT|DBL)_(MAX|MIN|EPSILON))\b",
    "note": NOTE_OR_DIRECTIVE_LINE,
}, message = "{path} spells a C limit macro; write std::numeric_limits<type>::lowest(), (max)(), quiet_NaN() or infinity():")
example(rejects = "c_limit_macros", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline std::size_t probe() { return SIZE_MAX; }\n"))
example(accepts = "c_limit_macros", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline std::size_t probe() { return (std::numeric_limits<std::size_t>::max)(); }\n"))

LIBC_MATH_NAMES = ("sqrt|cbrt|pow|exp|exp2|expm1|log|log2|log10|log1p|sin|cos|tan|asin|acos|atan|atan2|sinh|cosh|tanh|asinh|acosh|atanh|" +
                   "hypot|fabs|fmod|remainder|floor|ceil|trunc|lround|llround|nearbyint|rint|fma|fmin|fmax|fdim|copysign|ldexp|frexp|" +
                   "modf|scalbn|ilogb|logb|erf|erfc|tgamma|lgamma")

# The CUDA and HIP math API's names beyond C's, overloaded by type in C++ and spelled with a suffix in C.
VENDOR_MATH_NAMES = "rsqrt|rcbrt|rhypot|exp10|sincos|sinpi|cospi|sincospi|norm3d|rnorm3d|norm4d|rnorm4d|erfinv|erfcinv|normcdf|normcdfinv"

def _bare_libc_math(c):
    bare, typed = [], []
    for hit in c.hits("call"):
        code = re.sub("//.*$", "", hit.text, 1)
        if c.has("note", hit.line):
            continue
        if re.search(r"(^|[^A-Za-z0-9_])((" + LIBC_MATH_NAMES + "|" + VENDOR_MATH_NAMES + r")[fl])\s*\(", code):
            typed.append(hit)
        elif (re.search(r"(^|[^A-Za-z0-9_:.>]|(^|[^A-Za-z0-9_])::)(" + LIBC_MATH_NAMES + r")\s*\(", code) and
              not re.search(r"\b(void|auto|bool|float|double|[a-z0-9_]+_t)\s+(" + LIBC_MATH_NAMES + r")\s*\(", code)):
            bare.append(hit)
    denials = []
    if bare:
        denials.append(c.deny(bare, "%s calls a C math function bare; spell it std::sqrt(x) or std::atan2(y, x):" % c.path()))
    if typed:
        denials.append(c.deny(typed, "%s spells a math function by its float or long double name, which narrows a wider argument;\n" % c.path() +
                                     "            write std::fmax(x, 0.0f), or a vendor's overloaded rsqrt(x), whose overload follows the argument:"))
    return denials

check("bare_libc_math", _bare_libc_math, paths = CPP_SOURCES, view = "prose", unless = ["note"],
      patterns = {"call": "(" + LIBC_MATH_NAMES + "|" + VENDOR_MATH_NAMES + r")[fl]?\s*\(", "note": NOTE_OR_DIRECTIVE_LINE})
example(rejects = "bare_libc_math", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline float probe(float value) { return sqrt(value); }\n"))
example(rejects = "bare_libc_math", path = "include/usearch/probe.cuh",
        text = source_file("include/usearch/probe.cuh", "__device__ inline float probe(float value) { return fmaxf(value, 0.0f); }\n"))
example(rejects = "bare_libc_math", path = "include/usearch/probe.cuh",
        text = source_file("include/usearch/probe.cuh", "__device__ inline float probe(float value) { return rsqrtf(value); }\n"))
example(rejects = "bare_libc_math", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline float probe(float value) { return std::sqrtf(value); }\n"))
example(accepts = "bare_libc_math", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline float probe(float value) { return std::sqrt(value) + kernel.exp(value); }\n"))
example(accepts = "bare_libc_math", path = "include/usearch/probe.cuh",
        text = source_file("include/usearch/probe.cuh", "__device__ inline float probe(float value) { return std::fmax(rsqrt(value), 0.0f); }\n"))

check("preferred_aliases", paths = LIBRARY_SURFACE + ["verification/*.cpp"], view = "raw", unless = ["note"],
      patterns = {"alias": r"\bfu::preferred_(yield_t|atomic_ref)\b", "note": NOTE_LINE},
      message = "{path} names a ForkUnion alias meant for units that dispatch nothing; a lock takes fu::spin_mutex_t,\n" +
                "            a class's waiter is waiter_of<class_>, its reference atomic_ref_for_cpu_class<class_>:")
example(rejects = "preferred_aliases", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "using yield_t = fu::preferred_yield_t;\n"))
example(accepts = "preferred_aliases", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "using yield_t = waiter_of<class_>;\n"))

def _expected_bindings(c):
    bound = [hit for hit in c.hits(["participle", "suffixed"]) if not c.has("note", hit.line) and
             (c.has("suffixed", hit.line) or not c.has("status", hit.line))]
    if not bound:
        return []
    return [c.deny(bound, "%s binds an expected as [payload, participle]; the status half is `status` or `<verb>_status`:" % c.path())]

check("expected_bindings", _expected_bindings, paths = C_FAMILY_SOURCES, view = "raw", unless = ["status", "note"], patterns = {
    "participle": r"auto( const)?&? \[[a-z_]+, [a-z_]+\] =",
    "status": r"auto( const)?&? \[[a-z_]+, (status|[a-z]+(_[a-z]+)*_status)\] =",
    "suffixed": r"auto( const)?&? \[[a-z_]+_status, ",
    "note": NOTE_LINE,
})
example(rejects = "expected_bindings", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline void probe() { auto [value, inserted] = insert(); }\n"))
example(accepts = "expected_bindings", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline void probe() { auto [value, insert_status] = insert(); }\n"))

check("printf", paths = CPP_SOURCES, view = "raw", patterns = {"print": r"\b(std::)?(f|s)?printf\s*\(|\bputs\s*\("},
      message = "{path} prints through the C stdio family; write fmt::println(\"{} rows\", count):")
example(rejects = "printf", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline void probe() { printf(\"probe\\n\"); }\n"))
example(accepts = "printf", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline void probe() { fmt::println(\"probe\"); }\n"))

check("partial_prints", paths = CPP_SOURCES, view = "raw", unless = ["newline", "redraw"],
      patterns = {"print": r"fmt::print\(", "newline": r"\\n\"", "redraw": r"fmt::print\(\"\\r"},
      message = "{path} prints half a line; fold it into one fmt::println, with fmt::styled or fmt::join:")
example(rejects = "partial_prints", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline void probe() { fmt::print(\"probe\"); }\n"))
example(accepts = "partial_prints", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline void probe() { fmt::print(\"probe\\n\"); fmt::print(\"\\rprobe\"); }\n"))

check("stl_streams", paths = CPP_SOURCES, view = "raw",
      patterns = {"stream": r"std::[a-z_]*stream|std::(cout|cerr|cin|clog|endl)\b|#\s*include\s*<(iostream|sstream|fstream|ostream|istream|iomanip)>"},
      message = "{path} uses C++ iostreams; print through fmt::, read files through C stdio or mmap:")
example(rejects = "stl_streams", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "#include <iostream>\n"))
example(accepts = "stl_streams", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "#include <fmt/core.h>\n"))

check("ranges_templates", paths = LIBRARY_SURFACE, view = "raw", unless = ["note"],
      patterns = {"ranges": r"\bstd::(ranges|views)::|#\s*include\s*<(ranges|algorithm)>", "note": NOTE_LINE},
      message = "{path} pulls the std::ranges templates into the library; copy with std::memcpy, fill with a loop\n" +
                "            or std::memset, and include neither <algorithm> nor <ranges>:")
example(rejects = "ranges_templates", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "#include <algorithm>\n"))
example(accepts = "ranges_templates", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "#include <cstring>\n"))

check("memcpy_type_puns", paths = CPP_SOURCES, view = "raw",
      patterns = {"memcpy": r"\bmemcpy\s*\(\s*&[^,]*,\s*&", "size": r",\s*sizeof\s*\([^)]*\)\s*\)"},
      message = "{path} reinterprets one object through memcpy; write `auto bits = std::bit_cast<u64_t>(value);`:")
example(rejects = "memcpy_type_puns", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""inline unsigned probe(float value) {
    unsigned punned = 0;
    std::memcpy(&punned, &value, sizeof(value));
    return punned;
}
"""))
example(accepts = "memcpy_type_puns", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""inline unsigned probe(float value, char *bytes) {
    std::memcpy(bytes, &value, sizeof(value));
    return std::bit_cast<unsigned>(value);
}
"""))

RANGE_OPENER = r"(\{|(span|string_view|_view_t|_span_t)(<.*>)?( const)?( [a-z_]+)? *\() *$"

def _rebuilds_range(line):
    """Whether `line` rebuilds a range from the same expression's `.data()` and `.size()`, as a backreference would test."""
    for found in re.finditer(r"data\(\), *", line):
        start = found.start()
        if line[start - 1:start] == ".":
            end = start - 1
        elif line[start - 2:start] == "->":
            end = start - 2
        else:
            continue
        rest = line[found.end():]
        for begin in range(end):
            range_text = line[begin:end]
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.()>-]*", range_text) or not rest.startswith(range_text):
                continue
            if re.match(r"(\.|->)size\(\) *[})]", rest[len(range_text):]) and re.search(RANGE_OPENER, line[:begin]):
                return True
    return False

def _range_reconstruction(c):
    rebuilt = [hit for hit in c.hits("data") if _rebuilds_range(hit.text)]
    if not rebuilt:
        return []
    return [c.deny(rebuilt, "%s rebuilds a range from its own .data()/.size(); pass the range itself,\n" % c.path() +
                            "            or add the missing accessor or conversion:")]

check("range_reconstruction", _range_reconstruction, paths = CPP_SOURCES, exclude = ["include/usearch/utilities/types.hpp"], view = "raw",
      patterns = {"data": r"data\(\), *"})
example(rejects = "range_reconstruction", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline void probe(span_t values) { consume(std::span<int const>(values.data(), values.size())); }\n"))
example(accepts = "range_reconstruction", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline void probe(span_t values) { consume(values); }\n"))

check("data_null_probe", paths = CPP_SOURCES, view = "raw", patterns = {"probe": r"![A-Za-z_][A-Za-z0-9_.]*\.data\(\)|\.data\(\) *== *nullptr"},
      message = "{path} probes emptiness through .data(); write `if (values.empty())`:")
example(rejects = "data_null_probe", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline bool probe(span_t values) { return !values.data(); }\n"))
example(accepts = "data_null_probe", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline bool probe(span_t values) { return values.empty(); }\n"))

check("call_chained_subscript", paths = CPP_SOURCES, view = "raw", patterns = {"chained": r"[A-Za-z0-9_>]\([^()]*\)\["},
      message = "{path} subscripts a call result; write matrix(row, column) or results[index],\n" +
                "            never results.data()[index]:")
example(rejects = "call_chained_subscript", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline int probe(matrix_t matrix) { return matrix.entry(0)[1]; }\n"))
example(accepts = "call_chained_subscript", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline int probe(matrix_t matrix, int *owner) { return matrix(0, 1) + (*owner)[1]; }\n"))

check("binding_call_subscript", paths = BINDING_SOURCES + ["*.md"], exclude = ["test/*", "*test.*", "*_test.go", "python/*.c"], view = "raw",
      patterns = {"chained": r"[A-Za-z0-9_>\]]\(([^()]|\([^()]*\))*\)(\?|\.unwrap\(\))?\[($|[^\]^u]|u[^n])"},
      message = "{path} subscripts a call result; add an accessor taking the position, like matches.key(query, rank),\n" +
                "            or name the result first:")
example(rejects = "binding_call_subscript", path = "mojo/usearch/probe.mojo",
        text = source_file("mojo/usearch/probe.mojo", "    var key = matches.keys()[1]\n"))
example(rejects = "binding_call_subscript", path = "python/usearch/probe.py",
        text = source_file("python/usearch/probe.py", "import usearch\n\nFIRST = usearch.capabilities_compiled.split(\",\")[0]\n\"\"\"The first capability compiled in.\"\"\"\n"))
example(accepts = "binding_call_subscript", path = "mojo/usearch/probe.mojo",
        text = source_file("mojo/usearch/probe.mojo", "    var key = matches.key(0, 1)\n    return outcome.unsafe_bitcast[Int]()[]\n"))
example(accepts = "binding_call_subscript", path = "README.md",
        text = source_file("README.md", "[Matches](python/README.md)[^1] unpack as `keys, distances = matches`.\n"))

check("cuda_raw_atomics", paths = ["*.cu", "*.cuh", "*.hip"], view = "raw",
      patterns = {"atomic": r"(^|[^A-Za-z0-9_])atomic(Add|Sub|Or|And|Xor|CAS|Exch|Min|Max|Inc|Dec)(_block|_system)?\("},
      message = "{path} calls a CUDA atomic intrinsic; use cuda_atomic_ref with an explicit memory order:")
example(rejects = "cuda_raw_atomics", path = "src/probe.cuh",
        text = source_file("src/probe.cuh", "__device__ void probe(unsigned *word) { atomicAdd(word, 1u); }\n"))
example(accepts = "cuda_raw_atomics", path = "src/probe.cuh",
        text = source_file("src/probe.cuh", "__device__ void probe(unsigned *word) { cuda_atomic_ref<unsigned> {*word}.fetch_add(1u, relaxed_k); }\n"))

check("vendor_neutral", paths = ["include/usearch/utilities/vram_shards.hpp", "include/usearch/dense/vram_index.hpp",
                                 "include/usearch/dense/vram_index.cuh", "include/usearch/basic/vram_index.cuh"],
      view = "raw", patterns = {"vendor": r"(^|[^A-Za-z0-9_])(cuda|hip|metal)_[A-Za-z0-9_]"},
      message = "{path} is shared by every GPU vendor; its symbols say vram_*, and a vendor's calls stay in its own tower:")
example(rejects = "vendor_neutral", path = "include/usearch/dense/vram_index.hpp",
        text = source_file("include/usearch/dense/vram_index.hpp", "inline void probe(cuda_stream_t stream);\n"))
example(accepts = "vendor_neutral", path = "include/usearch/dense/vram_index.hpp",
        text = source_file("include/usearch/dense/vram_index.hpp", "inline void probe(vram_stream_t stream);\n"))

check("residency_branches", paths = ["src/*_index.*"], view = "raw", patterns = {
    "branch": r"is_(ram|vram|nvme)_index|gpu_vendor_of_index|gpu_vendor_t::|vendor_k|(home|residency)_\s*==|residency\s*!=\s*ram_residency_k|(home|residency)_of<|(if|while)\s*(constexpr\s*)?\([^)]*packs_on_device_k|packs_on_device_k\s*(==|!=|\?|&&|\|\|)|(==|!=|!|&&|\|\|)\s*[A-Za-z_:<>]*packs_on_device_k",
}, message = "{path} branches a C verb on residency or vendor; the face serves the verb or answers unsupported_k:")
example(rejects = "residency_branches", path = "src/dense_index.cpp",
        text = source_file("src/dense_index.cpp", "inline bool probe(index_t const &index) { return index.residency_ == residency_t::vram_k; }\n"))
example(accepts = "residency_branches", path = "src/dense_index.cpp",
        text = source_file("src/dense_index.cpp", "inline status_t probe(index_t const &index) { return index.face().probe(); }\n"))
example(rejects = "residency_branches", path = "src/dense_index.cpp",
        text = source_file("src/dense_index.cpp", "inline bool probe(residency_t residency) { return residency != ram_residency_k; }\n"))

check("deleted_verbs", paths = ["include/usearch/*/*_index.hpp", "include/usearch/*/*_indexes.hpp"], view = "raw",
      unless = ["assignment", "constructor"],
      patterns = {"delete": "= delete;", "assignment": r"operator\s*=", "constructor": r"^\s*(explicit\s+)?[A-Za-z_][A-Za-z0-9_]*\s*\("},
      message = "{path} deletes a verb; a face keeps every verb, answering unsupported_k or device_k where it serves none:")
example(rejects = "deleted_verbs", path = "include/usearch/dense/ram_index.hpp",
        text = source_file("include/usearch/dense/ram_index.hpp", r"""struct probe_index_t {
    status_t search(query_t query) = delete;
};
"""))
example(accepts = "deleted_verbs", path = "include/usearch/dense/ram_index.hpp",
        text = source_file("include/usearch/dense/ram_index.hpp", r"""struct probe_index_t {
    probe_index_t(probe_index_t const &) = delete;
};
"""))

check("absorb_split_exports_absent", paths = ["c/usearch/*.h", "src_stub/*", "tools/*"], view = "raw", patterns = {
    "verb": r"\busearch_[a-z]+_(absorb|split|compact)(_[a-z0-9]+)*\b|_(absorb|split|compact)(_plan)?_t\b|\"(absorb|split|compact)\"",
}, message = "{path} exports an absorb, split or compact verb; a reshard with several sources or targets serves it:")
example(rejects = "absorb_split_exports_absent", path = "c/usearch/probe.h",
        text = source_file("c/usearch/probe.h", "void usearch_probe_absorb(usearch_probe_absorb_t* arguments);\n"))
example(rejects = "absorb_split_exports_absent", path = "src_stub/probe.cpp",
        text = source_file("src_stub/probe.cpp", "struct usearch_probe_split_plan_t {};\n"))
example(rejects = "absorb_split_exports_absent", path = "tools/probe.cpp",
        text = source_file("tools/probe.cpp", "int probe(std::string_view verb) noexcept { return verb == \"compact\"; }\n"))
example(accepts = "absorb_split_exports_absent", path = "src_stub/probe.cpp",
        text = source_file("src_stub/probe.cpp", r"""void usearch_probe_reshard(usearch_probe_reshard_t* arguments);
void split_batch_into_shards(std::uint64_t splitmix64_state);
"""))
example(accepts = "absorb_split_exports_absent", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline void probe(probe_fold_t& fold, probe_candidate_t candidate) noexcept { fold.absorb(candidate); }\n"))

def _tower_isolation(c):
    if not c.added():
        return []
    base = c.path()[c.path().rfind("/") + 1:]
    vendor = re.match("vram_(nvidia|amd|apple)_", base)
    own = "vram_%s_" % (vendor.group(1) if vendor else "none")
    crossing = [hit for hit in c.hits("tower", scope = "file") if not own in hit.text]
    if not crossing:
        return []
    return [c.deny(crossing, "%s reaches into a vendor's tower; towers include only their own vendor, and shared headers none:" % c.path())]

check("tower_isolation", _tower_isolation, paths = ["include/usearch/*/vram_*", "include/usearch/*/ram_*", "include/usearch/*/nvme_*",
                                                    "include/usearch/*/sharded_*"],
      exclude = ["include/usearch/utilities/vram_device.hpp"], view = "raw", when = "always",
      patterns = {"tower": r"^\s*#\s*(include|embed)\s*\"usearch/[a-z_]+/vram_(nvidia|amd|apple)_"})
example(rejects = "tower_isolation", path = "include/usearch/dense/vram_amd_index.hpp",
        text = source_file("include/usearch/dense/vram_amd_index.hpp", "#include \"usearch/utilities/vram_nvidia_device.hpp\"\n"))
example(accepts = "tower_isolation", path = "include/usearch/dense/vram_amd_index.hpp",
        text = source_file("include/usearch/dense/vram_amd_index.hpp", "#include \"usearch/utilities/vram_amd_device.hpp\"\n"))

check("call_chained_call", paths = CPP_SOURCES, view = "raw", unless = ["operator"],
      patterns = {"chained": r"[A-Za-z0-9_>]\(\)\(", "operator": r"operator\(\)\("},
      message = "{path} calls a call result; slice an owning tensor directly, or name the first result:")
example(rejects = "call_chained_call", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline void probe(tensor_t values) { values.view()(range, slice); }\n"))
example(accepts = "call_chained_call", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline void probe(tensor_t values) { values(range, slice); }\n"))

check("call_value_unwrap", paths = CPP_SOURCES, view = "code", patterns = {"value": r"\)\.value\b([^(]|$)"},
      message = "{path} unwraps a call result with .value; bind it as auto [value, status] = call(...),\n" +
                "            and check the status:")
example(rejects = "call_value_unwrap", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline int probe(text_t text) { return parse(text).value; }\n"))
example(accepts = "call_value_unwrap", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline int probe(text_t text) { auto [value, status] = parse(text); static_assert(std::is_same_v<int, int> && std::is_integral<int>::value, \"The parsed value stays an int, so callers read it as one\"); return value; }\n"))

check("expected_local_binding", paths = CPP_SOURCES, view = "code", unless = ["keyword"], patterns = {
    "expected": r"^\s*([A-Za-z_]+::)?expected<[^()]*>(\s+const)?\s+[A-Za-z_][A-Za-z0-9_]*\s*(=|\{)\s*[A-Za-z_]",
    "keyword": r"^\s*(return|using|typedef|template)\b",
}, message = "{path} declares an expected<…> local; bind it as auto [value, status] = call(...):")
example(rejects = "expected_local_binding", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "    util::expected<matrix_t> made = matrix_t::make(2, 3);\n"))
example(rejects = "expected_local_binding", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "    expected<refine_report_t> const healed = heal_(shard_plans_);\n"))
example(rejects = "expected_local_binding", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "    sz::expected<text_t> joined {text_t::make(\"a\")};\n"))
example(accepts = "expected_local_binding", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "    auto [matrix, status] = matrix_t::make(2, 3);\n"))
example(accepts = "expected_local_binding", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "expected<index_t> make(config_t const &config) noexcept;\n"))
example(accepts = "expected_local_binding", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "    expected<cursor_t> cursor_init(std::span<key_t const> starts = {}) const noexcept;\n"))
example(accepts = "expected_local_binding", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""    expected<index_t> built {};
    expected<index_t> assigned = {};
"""))
example(accepts = "expected_local_binding", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "    expected<response_t> response {{}, status_t {status_code_t::would_block_k}};\n"))

check("iterator_laundering", paths = C_FAMILY_SOURCES, view = "raw", patterns = {"laundered": r"&\*[A-Za-z_]"},
      message = "{path} launders an iterator through &*; write `values.data() + offset`, or address the element:")
example(rejects = "iterator_laundering", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline int *probe(iterator_t first) { return &*first; }\n"))
example(accepts = "iterator_laundering", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline int *probe(span_t values, int offset) { return values.data() + offset; }\n"))

def _preprocessor_nesting(c):
    tangled = []
    pending = ""
    pending_line = 0
    guarded = 0
    level = 0
    opened_any = False
    chain = {}
    holds = {}
    inner_chain = {}
    touched = {}
    for hit in c.hits("directive", scope = "file"):
        number = hit.line
        line = hit.text
        if pending != "" and all([c.has("blank", between) for between in range(pending_line + 1, number)]):
            fields = [field for field in re.split("[ \t]+", line) if field != ""]
            if fields[0] == "#define" and len(fields) > 1 and fields[1] == pending:
                guarded = 1
        pending = ""
        directive = re.sub(r"^\s*#\s*", "", line, 1)
        keyword = re.sub("[^a-z].*$", "", directive, 1)
        added = c.is_added(number)
        if re.fullmatch("if(def|ndef)?", keyword):
            level += 1
            chain[level] = False
            holds[level] = False
            inner_chain[level] = False
            touched[level] = added
            if level == 1 and keyword == "ifndef" and not opened_any:
                pending = re.sub(r"\s.*$", "", re.sub(r"^ifndef\s+", "", directive, 1), 1)
                pending_line = number
            opened_any = True
            if level > 1:
                holds[level - 1] = True
            if level - guarded > 2 and touched[level]:
                tangled.append("line %d: opens a third conditional level; fold two conditions into one line" % number)
            continue
        if keyword == "elif" and level:
            chain[level] = True
            if added:
                touched[level] = True
            continue
        if keyword == "else" and level:
            if added:
                touched[level] = True
            continue
        if keyword == "endif" and level:
            if added:
                touched[level] = True
            is_guard = level == 1 and guarded
            if not is_guard and touched.get(level) and chain.get(level) and inner_chain.get(level):
                tangled.append("line %d: closes an #elif chain that holds another #elif chain" % number)
            if not is_guard and touched.get(level) and holds.get(level) and not re.search(r"//\s*[^\s]", line):
                tangled.append("line %d: closes a conditional that holds another; name it: #endif // <condition>" % number)
            if level > 1:
                if chain.get(level):
                    inner_chain[level - 1] = True
                if touched.get(level):
                    touched[level - 1] = True
            if is_guard:
                guarded = 0
            level -= 1
    if not tangled:
        return []
    return [c.deny(tangled, "%s tangles its preprocessor conditionals; two levels at most, no #elif chain inside another,\n" % c.path() +
                            "            and an #endif closing a nested pair names its condition:")]

# Every finding needs an added directive, and the guard's `#define` must follow its `#ifndef` past blank lines only.
check("preprocessor_nesting", _preprocessor_nesting, paths = C_FAMILY_SOURCES, view = "raw", unless = ["blank"],
      patterns = {"directive": r"^\s*#", "blank": r"^[ \t]*$"})
example(rejects = "preprocessor_nesting", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""#if PROBE_FIRST
#if PROBE_SECOND
#if PROBE_THIRD
inline int probe() { return 3; }
#endif // PROBE_THIRD
#endif // PROBE_SECOND
#endif // PROBE_FIRST
"""))
example(accepts = "preprocessor_nesting", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""#if PROBE_FIRST
#if PROBE_SECOND
inline int probe() { return 2; }
#endif
#endif // PROBE_FIRST
"""))
example(rejects = "preprocessor_nesting", path = "include/@project_include_prefix@/probe.hpp",
        text = source_file("include/@project_include_prefix@/probe.hpp", "#ifndef PROBE_HPP\r\n#define PROBE_HPP\r\n#if PROBE_FIRST\r\n#if PROBE_SECOND\r\ninline int probe() noexcept { return 2; }\r\n#endif // PROBE_SECOND\r\n#endif // PROBE_FIRST\r\n#endif // PROBE_HPP\r\n"))

REQUIRED_NAME = r"[A-Za-z_][A-Za-z0-9_:]*(<[^()&|]*>)?"

def _requires_clauses(c):
    verdicts = []
    negated = c.hits("negated")
    if negated:
        verdicts.append(c.deny(negated, "%s opens a requires-clause with a negation; leave the fallback unconstrained, name the\n" % c.path() +
                                        "            alternative as a concept of its own, or branch with if constexpr:"))
    wrapped = c.hits("wrapped")
    if wrapped:
        verdicts.append(c.deny(wrapped, "%s wraps plain names in parentheses; write `requires concept<type_> && other<type_>`:" % c.path()))
    return verdicts

check("requires_clauses", _requires_clauses, paths = CPP_SOURCES, view = "raw", patterns = {
    "negated": r"^[^/*]*requires\s*\(\s*!",
    "wrapped": r"^[^/*]*requires\s*\(\s*" + REQUIRED_NAME + r"(\s*(&&|\|\|)\s*" + REQUIRED_NAME + r")*\s*\)\s*$",
})
example(rejects = "requires_clauses", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""template <typename type_>
    requires (!bounded<type_>)
struct probe {};
"""))
example(accepts = "requires_clauses", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""template <typename type_>
    requires bounded<type_> && other<type_>
struct probe {};
"""))

def _mutable_and_const_cast(c):
    if not c.added():
        return []
    hits = [hit for hit in c.hits("cast", scope = "file") if not c.has("note", hit.line) and
            not "standard_atomic_ref(value_type_ const& word) noexcept : word_(const_cast<value_type_&>(word))" in hit.text]
    if not hits:
        return []
    return [c.deny(hits, "%s writes through const; make the member that locks or writes non-const, a const reader loads\n" % c.path() +
                         "            through standard_atomic_ref<T const>, the only const_cast allowed:")]

check("mutable_and_const_cast", _mutable_and_const_cast, paths = CPP_SOURCES, view = "prose", when = "always",
      patterns = {"cast": r"\bmutable\b|\bconst_cast\b", "note": r"^\s*(//|/\*|\*)"})
example(rejects = "mutable_and_const_cast", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline int &probe(int const &value) { return const_cast<int &>(value); }\n"))
example(accepts = "mutable_and_const_cast", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""/** Takes the mutable span rather than reaching for const_cast. */
inline int &probe(int &value) { return value; }
"""))

check("host_threads", paths = ["*.cu", "*.cuh", "*.hip"], view = "raw",
      patterns = {"thread": r"\bstd::(thread|jthread|async)\b|#include\s*<thread>|\bpthread_"},
      message = "{path} spawns host threads in a GPU backend; orchestrate devices with per-device\n" +
                "            non-blocking cudaStream_t + cudaEvent_t from one host thread:")
example(rejects = "host_threads", path = "src/probe.cuh",
        text = source_file("src/probe.cuh", "inline void probe() { std::thread worker; }\n"))
example(accepts = "host_threads", path = "src/probe.cuh",
        text = source_file("src/probe.cuh", "inline void probe(cudaStream_t stream, cudaEvent_t event) { cudaStreamWaitEvent(stream, event); }\n"))

check("gcc_atomics", paths = CPP_SOURCES, view = "raw", patterns = {"builtin": "__atomic_[a-z_]+|__builtin_[a-z_]+|__ATOMIC_[A-Z_]+"},
      message = "{path} uses a GCC atomic builtin; write atomic_ref_t {word}.load(std::memory_order_acquire) through\n" +
                "            the class's ForkUnion atomic reference, naming the memory order at every access:")
example(rejects = "gcc_atomics", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline int probe(int *word) { return __atomic_load_n(word, __ATOMIC_ACQUIRE); }\n"))
example(accepts = "gcc_atomics", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline int probe(int *word) { return atomic_ref_t {*word}.load(std::memory_order_acquire); }\n"))

def _annotate_release_before_unlock(c):
    words = []
    for hit in c.hits("acquire", scope = "file"):
        word = hit.text[hit.start:hit.end][len("annotate_acquire("):]
        if not word in words:
            words.append(word)
    if not words:
        return []
    probed = " " + " ".join(sorted(words)) + " "
    releases = {hit.line: hit.text for hit in c.hits("release", scope = "file")}
    misplaced = []
    inside = False
    for number, line in _hit_texts(c, ["started", "finished", "release"]):
        if c.has("started", number):
            word = re.search("&[a-z_]+", line).group(0)
            inside = True
            previous = number - 1
            for _ in range(number):
                if previous < 1 or not (c.has("blank", previous) or c.has("comment", previous)):
                    break
                previous -= 1
            if (" " + word + " ") in probed and not ("annotate_release(" + word + ")") in releases.get(previous, ""):
                misplaced.append("%s:%d: %s" % (c.path(), number, line))
        if c.has("finished", number):
            inside = False
        if inside and "annotate_release(" in line:
            misplaced.append("%s:%d: %s" % (c.path(), number, line))
    if not misplaced:
        return []
    return [c.deny(misplaced, "%s misplaces the release of a probed word; write annotate_release(&word) immediately\n" % c.path() +
                              "            before annotate_unlock_started(&word), never inside the bracket:")]

# The release must sit on the last line before the bracket that is neither blank nor a `//` comment.
check("annotate_release_before_unlock", _annotate_release_before_unlock, paths = CPP_SOURCES, view = "raw",
      unless = ["acquire", "started", "finished", "release", "blank", "comment"], patterns = {
    "annotate": "annotate_",
    "acquire": r"annotate_acquire\(&[a-z_]*",
    "started": r"annotate_unlock(_shared)?_started\(&[a-z_]+\)",
    "finished": r"annotate_unlock(_shared)?_finished\(",
    "release": r"annotate_release\(",
    "blank": r"^\s*$",
    "comment": r"^\s*//",
})
example(rejects = "annotate_release_before_unlock", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""inline void probe(int *word) {
    annotate_acquire(&word);
    annotate_unlock_started(&word);
    annotate_unlock_finished(&word);
}
"""))
example(accepts = "annotate_release_before_unlock", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""inline void probe(int *word) {
    annotate_acquire(&word);
    annotate_release(&word);
    annotate_unlock_started(&word);
    annotate_unlock_finished(&word);
}
"""))

def _quotient_compared_to_zero(c):
    quotients = [hit for hit in c.hits("zero")
                 if re.search(r"/\s*[A-Za-z_][A-Za-z0-9_.()]*\s*[=!]=+\s*0([^.0-9]|$)", re.sub("#.*", "", re.sub("//.*", "", hit.text, 1), 1))]
    if not quotients:
        return []
    return [c.deny(quotients, "%s compares an integer quotient against zero; write `numerator < denominator`:" % c.path())]

check("quotient_compared_to_zero", _quotient_compared_to_zero, view = "raw", patterns = {"zero": r"[=!]=+\s*0"},
      paths = ["*.c", "*.h", "*.hpp", "*.cpp", "*.cu", "*.cuh", "*.hip", "*.rs", "*.zig", "*.go", "*.cs", "*.java", "*.swift", "*.ts",
               "*.js", "*.mojo", "*.py"])
example(rejects = "quotient_compared_to_zero", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline bool probe(int numerator, int denominator) { return numerator / denominator == 0; }\n"))
example(accepts = "quotient_compared_to_zero", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline bool probe(int numerator, int denominator) { return numerator < denominator; }\n"))

check("cpython_format_shortcuts", paths = ["python/*.c", "python/*.h"], view = "code",
      patterns = {"shortcut": r"\b(Py_BuildValue|PyArg_Parse[A-Za-z]*|PyArg_UnpackTuple)\s*\("},
      message = "{path} calls a format-string shortcut of the C API; walk the arguments by hand and build results with\n" +
                "            PyDict_New / PyLong_FromSize_t and usearch_py_dict_steal_item:")
example(rejects = "cpython_format_shortcuts", path = "python/probe.c",
        text = source_file("python/probe.c", "static int probe(PyObject *arguments, int *value) { return PyArg_ParseTuple(arguments, \"i\", value); }\n"))
example(accepts = "cpython_format_shortcuts", path = "python/probe.c",
        text = source_file("python/probe.c", "static PyObject *probe(PyObject *const *arguments, Py_ssize_t count) { return PyLong_FromSize_t(count); }\n"))

check("python_version_probe", paths = ["*.py", "*.pyi"], view = "raw", patterns = {"version": r"sys\.version[^_]"},
      message = "{path} parses `sys.version`, a human-readable string; use `sys.version_info` for\n" +
                "            comparisons or `platform.python_version()` for display:")
example(rejects = "python_version_probe", path = "python/probe.py",
        text = source_file("python/probe.py", "import sys\n\nBANNER = \"Python \" + sys.version.strip()\n\"\"\"The banner the tool prints.\"\"\"\n"))
example(accepts = "python_version_probe", path = "python/probe.py",
        text = source_file("python/probe.py", "import sys\n\nMODERN = sys.version_info >= (3, 10)\n\"\"\"Whether the interpreter is recent.\"\"\"\n"))

check("python_array_annotations", paths = ["*.py", "*.pyi"], view = "raw", unless = ["comment"],
      patterns = {"array": r"(->|:)[^=#]*\b(np|numpy)\.ndarray\b", "comment": r"^\s*#"},
      message = "{path} annotates a bare np.ndarray; name the dtype, as npt.NDArray[np.float32], or take\n" +
                "            npt.ArrayLike for inputs:")
example(rejects = "python_array_annotations", path = "python/probe.py", text = source_file("python/probe.py", r"""import numpy as np


def probe(values: np.ndarray) -> int:
    return len(values)
"""))
example(accepts = "python_array_annotations", path = "python/probe.py", text = source_file("python/probe.py", r"""import numpy.typing as npt


def probe(values: npt.ArrayLike) -> int:
    return len(values)
"""))

DERIVED_TYPE = (r"(^|[^A-Za-z0-9_])(struct|class)\s+((alignas\([^)]*\)|\[\[[^\]]*\]\])\s+)*[A-Za-z_][A-Za-z0-9_]*(<[^;{]*>)?(\s+final)?\s*:([^:]|$)|" +
                r"^\s*:\s*(public|protected|private|virtual)\s")

def _inheritance_and_locks(c):
    verdicts = []
    derived = []
    for hit in c.hits("derived"):
        code = re.sub(QUOTED_STRING, "", hit.text)
        if re.search(DERIVED_TYPE, code) and not re.search(r"(^|[^A-Za-z0-9_])enum\s+(class|struct)\s", code):
            derived.append(hit)
    if derived:
        verdicts.append(c.deny(derived, "%s derives one type from another in library code; hold the shared part as a member:" % c.path()))
    locks = c.hits("lock")
    if locks:
        verdicts.append(c.deny(locks, "%s locks through the standard library in library code; take the ForkUnion lock or waiter the caller passes:" % c.path()))
    return verdicts

check("inheritance_and_locks", _inheritance_and_locks, paths = ENGINE_HEADERS, view = "code", patterns = {
    "derived": DERIVED_TYPE,
    "lock": r"\bstd::(lock_guard|unique_lock|shared_lock|scoped_lock|condition_variable[a-z_]*)\b|#\s*include\s*<(thread|condition_variable)>",
})
example(rejects = "inheritance_and_locks", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "struct probe_t : shared_t {};\n"))
example(accepts = "inheritance_and_locks", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""enum class probe_kind_t : int { first_k, second_k };
struct probe_t {
    shared_t shared_;
};
"""))

check("standard_atomics", paths = ENGINES_AND_SOURCES, view = "code",
      patterns = {"atomic": r"\bstd::atomic(_ref|_flag)?\b|#\s*include\s*<atomic>|\.notify_(all|one)\s*\("},
      message = "{path} uses a standard atomic; take the class's ForkUnion atomic reference and wait through its waiter:")
example(rejects = "standard_atomics", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline void probe() { std::atomic<int> word; }\n"))
example(accepts = "standard_atomics", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline void probe(int &word) { atomic_ref_t {word}.store(1, std::memory_order_release); }\n"))

LIBRARY_SLEEP = (r"(^|[^A-Za-z0-9_])(nanosleep|usleep|sleep|sched_yield)\s*\(|\bsleep_(for|until)\b|\bstd::this_thread\b|" +
                 r"standard_yield_t\s*\{\s*\}|=\s*(fu::)?standard_yield_t\b")

def _library_sleeps(c):
    sleeps = [hit for hit in c.hits("sleep") if re.search(LIBRARY_SLEEP, re.sub(QUOTED_STRING, "", hit.text))]
    if not sleeps:
        return []
    return [c.deny(sleeps, "%s sleeps or yields in an engine; wait through the waiter or pause src/ passes:" % c.path())]

check("library_sleeps", _library_sleeps, paths = ENGINE_HEADERS, view = "code", patterns = {"sleep": LIBRARY_SLEEP})
example(rejects = "library_sleeps", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline void probe() { std::this_thread::yield(); }\n"))
example(accepts = "library_sleeps", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline void probe(int const &word) { waiter_t::wait(&word, 0); }\n"))
example(rejects = "library_sleeps", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline void probe(int const &word) { fu::standard_yield_t {}(&word, 0, 0u); }\n"))
example(rejects = "library_sleeps", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""template <typename wait_type_ = fu::standard_yield_t>
struct probe {};
"""))

check("capability_masks_in_engines", paths = ENGINE_HEADERS, view = "code", unless = ["kit"], patterns = {
    "mask": r"^\s*((static|inline|constexpr)\s+)*nk_capability_t(\s+const)?\s+[A-Za-z_][A-Za-z0-9_]*\s*(;|=|\{)|[(,]\s*nk_capability_t(\s+const)?\s+[A-Za-z_][A-Za-z0-9_]*\s*([,)=]|$)",
    "kit": r"\scapability_k\s*=",
}, message = "{path} holds or takes a NumKong capability mask under include/; take the kits src/ picks under it:")
example(rejects = "capability_masks_in_engines", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline void probe(nk_capability_t mask) {}\n"))
example(accepts = "capability_masks_in_engines", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""struct probe_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
};
"""))

def _classes_out_of_engines(c):
    named = c.hits("class", scope = "file") if c.added() else []
    if not named:
        return []
    return [c.deny(named, "%s names a CPU or GPU class under include/; an engine takes the kits src/ picks per class:" % c.path())]

check("classes_out_of_engines", _classes_out_of_engines, paths = ENGINE_HEADERS, view = "code", when = "always",
      patterns = {"class": r"(^|[^A-Za-z0-9_])(cpu|gpu)_class_t|_variants_"})
example(rejects = "classes_out_of_engines", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline void probe(cpu_class_t kind) {}\n"))
example(accepts = "classes_out_of_engines", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""template <typename kit_>
inline void probe(kit_ kit) {}
"""))

check("widened_accumulation", paths = TESTS_AND_BENCHMARKS, view = "code",
      patterns = {"accumulate": r"\+=", "widen": r"__bfloat162float\s*\(|__half2float\s*\("},
      message = "{path} accumulates hand-widened BFloat16; widen once with nk::cast, then reduce with\n" +
                "            nk::dot, nk::dots_unpacked or nk::reduce_moments:")
example(rejects = "widened_accumulation", path = "test/probe.cu",
        text = source_file("test/probe.cu", "void test_probe(__nv_bfloat16 const *values, float *total) { *total += __bfloat162float(values[0]); }\n"))
example(accepts = "widened_accumulation", path = "test/probe.cu",
        text = source_file("test/probe.cu", "void test_probe(nk::vector_span<bf16_t> values, float *total) { *total = nk::reduce_moments(values).sum; }\n"))

NODE_ID_ALIAS = r"^\s*using node_id_t = (node_id_type_|typename [^;]+::node_id_t);"
NODE_ID_WIDTH = r"(^|[^A-Za-z0-9_])u32_t\s+node([^A-Za-z0-9_]|$)|0xFFFFFFFF|static_cast<u32_t>\(node"
WIDTH_FREE_EXTENSIONS = [".h", ".hpp", ".cuh", ".hip", ".metal"]

def _node_id_width(c):
    verdicts = []
    for directory in c.setting("width_free_directories"):
        if not c.path().startswith(directory + "/") or not any([c.path().endswith(extension) for extension in WIDTH_FREE_EXTENSIONS]):
            continue
        alias_uses = r"(^|[^A-Za-z0-9_])node_id_t([^A-Za-z0-9_]|$)|"
        if any([re.search(NODE_ID_ALIAS, line) for line in (c.read("index", c.path()) or "").split("\n")]):
            alias_uses = ""
        widths = [hit for hit in c.hits("width") if not c.has("alias", hit.line) and re.search(alias_uses + NODE_ID_WIDTH, hit.text)]
        if widths:
            verdicts.append(c.deny(widths, "%s names a node ID width; the utilities and basic engines take node_id_type_, and the concrete\n" % c.path() +
                                           "            width lives in dense/types.hpp and src/:"))
    return verdicts

check("node_id_width", _node_id_width, paths = ["*" + extension for extension in WIDTH_FREE_EXTENSIONS], view = "code",
      unless = ["alias"], patterns = {"width": r"(^|[^A-Za-z0-9_])node_id_t([^A-Za-z0-9_]|$)|" + NODE_ID_WIDTH, "alias": NODE_ID_ALIAS})
example(rejects = "node_id_width", path = "include/usearch/utilities/probe.hpp",
        text = source_file("include/usearch/utilities/probe.hpp", "inline int probe(node_id_t node) { return 0; }\n"))
example(accepts = "node_id_width", path = "include/usearch/utilities/probe.hpp",
        text = source_file("include/usearch/utilities/probe.hpp", r"""template <typename node_id_type_>
struct probe {
    using node_id_t = node_id_type_;
    inline int at(node_id_type_ node) { return 0; }
};
"""))
example(accepts = "node_id_width", path = "include/usearch/basic/probe.hpp",
        text = source_file("include/usearch/basic/probe.hpp", r"""template <typename node_id_type_>
struct probe {
    using node_id_t = node_id_type_;
    using shard_node_t = shard_node<node_id_t>;
    inline node_id_t at(std::size_t ordinal) { return static_cast<node_id_t>(ordinal); }
};
"""))
example(rejects = "node_id_width", path = "include/usearch/basic/probe.hpp",
        text = source_file("include/usearch/basic/probe.hpp", "inline int probe(u32_t node) { return 0; }\n"))

# The brace walk reads only the lines holding a brace, `;`, `)` or a keyword it classifies a brace by.
SCOPE_TOKENS = r"[{};)]|(^|[^A-Za-z0-9_])(struct|class|union|enum|namespace)([^A-Za-z0-9_]|$)"

def _record_scope():
    """The brace stack the member checks share: each depth's kind is `record`, `code` or `namespace`."""
    return {"depth": 0, "statement": "", "kind": {}}

def _step_scope(scope, code):
    """Steps the brace stack over one comment-free line, after the line was judged."""
    scope["statement"] = scope["statement"] + " " + code
    kind = scope["kind"]
    for position in range(len(code)):
        character = code[position]
        if character == "{":
            scope["depth"] += 1
            depth = scope["depth"]
            statement = scope["statement"]
            if kind.get(depth - 1, "") == "code":
                kind[depth] = "code"
            elif (re.search("(^|[^A-Za-z0-9_])(struct|class|union)([^A-Za-z0-9_]|$)", statement) and
                  not re.search("(^|[^A-Za-z0-9_])enum([^A-Za-z0-9_]|$)", statement) and not ")" in statement):
                kind[depth] = "record"
            elif re.search("(^|[^A-Za-z0-9_])namespace([^A-Za-z0-9_]|$)", statement):
                kind[depth] = "namespace"
            else:
                kind[depth] = "code"
            scope["statement"] = ""
        elif character == "}":
            if scope["depth"] > 0:
                kind.pop(scope["depth"], None)
                scope["depth"] -= 1
            scope["statement"] = ""
        elif character == ";":
            scope["statement"] = ""

def _in_record(scope):
    return scope["kind"].get(scope["depth"], "") == "record"

def _bool_members(c):
    flags = []
    scope = _record_scope()
    for number, line in _hit_texts(c, "scope"):
        if (_in_record(scope) and c.is_added(number) and not re.match(r"\s*bool\s+operator", line) and
            not re.match(r"\s*bool[^=;{(]*\(", line) and
            re.match(r"\s*bool\s+(const\s+)?[A-Za-z_][A-Za-z0-9_]*\s*(=[^;]*|\{[^}]*\})?;\s*$", line)):
            flags.append("line %d: %s" % (number, line))
        _step_scope(scope, line)
    if not flags:
        return []
    return [c.deny(flags, "%s adds a bool member; an enum, a type or a protocol says what a flag would:" % c.path())]

check("bool_members", _bool_members, paths = ENGINES_AND_SOURCES, unless = ["scope"],
      patterns = {"member": r"^\s*bool\s+(const\s+)?[A-Za-z_][A-Za-z0-9_]*\s*(=[^;]*|\{[^}]*\})?;\s*$", "scope": SCOPE_TOKENS})
example(rejects = "bool_members", path = "include/usearch/probe.hpp", text = source_file("include/usearch/probe.hpp", r"""struct probe_t {
    bool sorted_ = false;
};
"""))
example(accepts = "bool_members", path = "include/usearch/probe.hpp", text = source_file("include/usearch/probe.hpp", r"""struct probe_t {
    static constexpr bool sortable_k = true;
    ordering_t ordering_ = ordering_t::unsorted_k;
    inline void sort() { bool done = false; }
};
"""))
example(rejects = "bool_members", path = "include/usearch/probe.hpp", text = source_file("include/usearch/probe.hpp", r"""struct probe_t {
    bool operator==(probe_t const &) const = default;
    bool sorted_ = false;
};
"""))
example(accepts = "bool_members", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""/** Plans one step. */
template <typename scalar_type_>
struct sample_plan {
    static constexpr int width_k = 4;
};

/** Counts one step. */
template <typename scalar_type_>
constexpr int count_steps();

/** Names one type. */
template <typename scalar_type_>
using step_alias = scalar_type_;
"""))

def _owned_beside_pointer(c):
    if not c.hits("unique", scope = "file") or not c.hits("pointer", scope = "file"):
        return []
    pairs = []
    scope = _record_scope()
    owned = {}
    pointing = {}
    lines = {}
    for number, line in _hit_texts(c, "scope"):
        lines[number] = line
        if _in_record(scope):
            depth = scope["depth"]
            unique = re.search(r"std::unique_ptr<[^;=]*>\s+[A-Za-z_][A-Za-z0-9_]*\s*(=[^;]*|\{[^}]*\})?;", line)
            if unique:
                held = re.sub(r"[,>].*$", "", line[unique.start() + 16:], 1)
                held = re.sub(r"^\s+|\s+$|\[\]$", "", held)
                owned["%d %s" % (depth, held)] = number
            elif re.search(r"^\s*[A-Za-z_][A-Za-z0-9_:<>]*(\s+const)?\s*\*\s*(const\s+)?[A-Za-z_][A-Za-z0-9_]*\s*(=[^;]*|\{[^}]*\})?;", line):
                held = re.sub(r"(\s+const)?\s*\*.*$", "", re.sub(r"^\s*", "", line, 1), 1)
                pointing["%d %s" % (depth, held)] = number
        closing = scope["depth"]
        _step_scope(scope, line)
        if scope["depth"] < closing:
            prefix = "%d " % closing
            for key, owner in owned.items():
                if not key.startswith(prefix) or not key in pointing:
                    continue
                if c.is_added(owner):
                    pairs.append("line %d: %s" % (owner, lines[owner]))
                if c.is_added(pointing[key]):
                    pairs.append("line %d: %s" % (pointing[key], lines[pointing[key]]))
            for key in [key for key in owned.keys() if key.startswith(prefix)]:
                owned.pop(key)
            for key in [key for key in pointing.keys() if key.startswith(prefix)]:
                pointing.pop(key)
    if not pairs:
        return []
    return [c.deny(pairs, "%s holds an owning unique_ptr beside a raw pointer to the same type; ownership is a type,\n" % c.path() +
                          "            and a non-owning handle is the absence of an owner, so keep one member:")]

check("owned_beside_pointer", _owned_beside_pointer, paths = ENGINES_AND_SOURCES, unless = ["scope"], patterns = {
    "scope": SCOPE_TOKENS,
    "unique": r"std::unique_ptr<[^;=]*>\s+[A-Za-z_][A-Za-z0-9_]*\s*(=[^;]*|\{[^}]*\})?;",
    "pointer": r"^\s*[A-Za-z_][A-Za-z0-9_:<>]*(\s+const)?\s*\*\s*(const\s+)?[A-Za-z_][A-Za-z0-9_]*\s*(=[^;]*|\{[^}]*\})?;",
})
example(rejects = "owned_beside_pointer", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""struct probe_t {
    std::unique_ptr<device_t> owned_;
    device_t *pointed_;
};
"""))
example(accepts = "owned_beside_pointer", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""struct probe_t {
    std::unique_ptr<device_t> device_;
    stream_t *stream_;
};
"""))

check("dense_f64", paths = within(["include/usearch/dense"], [".h", ".hpp", ".cuh", ".hip", ".metal"]), view = "code", unless = ["kept"], patterns = {
    "widened": r"(^|[^A-Za-z0-9_])(f64_t|double)((\s+const)?\s*[*&]*\s+|\s*>\s+)[A-Za-z_]*(score|distance|accumulat|product)[A-Za-z0-9_]*|using [A-Za-z_]*(score|distance|accumulat|product)[A-Za-z0-9_]* = (f64_t|double)",
    "kept": "usearch_distance_t|multiply<f64_t>|products.*f64|f64.*products",
}, message = "{path} widens a score, distance, accumulator or product to F64; spell NumKong's per-input\n" +
             "            result alias, as Numeric Precision in CONTRIBUTING.md says:")
example(rejects = "dense_f64", path = "include/usearch/dense/probe.hpp",
        text = source_file("include/usearch/dense/probe.hpp", "inline void probe() { f64_t distance = 0; }\n"))
example(accepts = "dense_f64", path = "include/usearch/dense/probe.hpp",
        text = source_file("include/usearch/dense/probe.hpp", r"""inline void probe(std::span<f64_t> sums) {
    f64_t total = 0;
}
"""))
example(accepts = "dense_f64", path = "include/usearch/dense/probe.hpp",
        text = source_file("include/usearch/dense/probe.hpp", r"""inline void probe() {
    dot_result_t distance = 0;
    usearch_distance_t reported_distance = 0;
}
"""))

def _hot_entry_asserts(c):
    unpinned = []
    braces = _hit_texts(c, "brace")
    for entry in c.hits("entry"):
        if re.search(r";\s*$", entry.text) and not "{" in entry.text:
            continue
        depth = 0
        closing = 0
        for number, code in braces:
            if number < entry.line:
                continue
            depth += code.count("{") - code.count("}")
            if depth <= 0 and "}" in code:
                closing = number
                break
        if closing and not [number for number in range(closing + 1, closing + 6) if c.has("assert", number)]:
            unpinned.append("line %d: %s" % (entry.line, entry.text))
    if not unpinned:
        return []
    return [c.deny(unpinned, "%s adds a hot entry without pinning its size; a struct a thread moves along a hot path is 8, 16\n" % c.path() +
                             "            or 32 bytes, so pin it right below with static_assert(sizeof(entry_t) == 16, \"<why that size>\"):")]

check("hot_entry_asserts", _hot_entry_asserts, paths = ENGINE_HEADERS, unless = ["brace", "assert"], patterns = {
    "entry": r"^\s*(template\s*<[^>]*>\s*)?struct\s+(alignas\([^)]*\)\s+)?[A-Za-z_][A-Za-z0-9_]*(_entry_t|_match_t|_node_t|_flight|_payload)([^A-Za-z0-9_]|$)",
    "brace": "[{}]",
    "assert": r"static_assert\s*\(\s*sizeof\s*\(",
})
example(rejects = "hot_entry_asserts", path = "include/usearch/dense/probe.hpp",
        text = source_file("include/usearch/dense/probe.hpp", r"""struct probe_entry_t {
    u32_t node;
    f32_t distance;
};
"""))
example(accepts = "hot_entry_asserts", path = "include/usearch/dense/probe.hpp",
        text = source_file("include/usearch/dense/probe.hpp", r"""struct probe_entry_t {
    u32_t node;
    f32_t distance;
};
static_assert(sizeof(probe_entry_t) == 8, "A probe entry packs eight to a cache line, so a walk reads them in one pass");
"""))

DENSE_WORD = r"(^|[^A-Za-z0-9_])(rows?|vectors?|dimensions?|norms?|heads?)([^A-Za-z0-9_]|$)"

def _utilities_vocabulary(c):
    hits = c.hits("word")
    dense_words = [hit for hit, line in zip(hits, without_external_names(c, [hit.line for hit in hits], [re.sub(QUOTED_STRING, "", hit.text) for hit in hits]))
                   if re.search(DENSE_WORD, line)]
    if not dense_words:
        return []
    return [c.deny(dense_words, "%s speaks of rows, vectors, dimensions, norms or heads in a utility; the utilities know entries,\n" % c.path() +
                                "            nodes, offsets and queries, and the dense words live in dense/:")]

check("utilities_vocabulary", _utilities_vocabulary, paths = within(["include/usearch/utilities"], [".h", ".hpp", ".cuh", ".hip", ".metal"]),
      view = "code", patterns = {"word": DENSE_WORD})
example(rejects = "utilities_vocabulary", path = "include/usearch/utilities/probe.hpp",
        text = source_file("include/usearch/utilities/probe.hpp", "inline void probe(std::size_t rows) {}\n"))
example(accepts = "utilities_vocabulary", path = "include/usearch/utilities/probe.hpp",
        text = source_file("include/usearch/utilities/probe.hpp", "inline void probe(std::size_t entries_count, nk::matrix_span<f32_t> entries) {}\n"))
example(warns = "abstraction_growth", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""template <typename type_>
struct probe {};
"""))
example(accepts = "utilities_vocabulary", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""struct probe_t {
    bool operator==(probe_t const &) const = default;
    bool empty() const;
    inline bool full() const { return true; }
};
"""))

def _vocabulary_table(c):
    working = c.read("worktree", "CONTRIBUTING.md")
    if working == None:
        return []
    staged = c.read("index", "CONTRIBUTING.md")
    text = working if staged == c.read("head", "CONTRIBUTING.md") else (staged or "")
    table = []
    inside = False
    for line in text.split("\n"):
        if line.startswith("### Vocabulary"):
            inside = True
            continue
        if line.startswith("#"):
            inside = False
        if inside and line.startswith("|"):
            table.append(line)
    missing = ""
    for word in c.setting("identifier_words_refused") + c.setting("ownership_words_refused") + c.setting("member_names_refused"):
        if not any([re.search("(^|[^A-Za-z0-9_])" + word + "([^A-Za-z0-9_]|$)", line) for line in table]):
            missing += " " + word
    if missing == "":
        return []
    return [c.deny([""], "CONTRIBUTING.md's Vocabulary table lacks the refused words:%s;\n" % missing +
                         "            add each beside the word that replaces it")]

check("vocabulary_table", _vocabulary_table, trigger = "tree")
example(rejects = "vocabulary_table", path = "CONTRIBUTING.md", text = r"""### Vocabulary

| Concept | Word | Refused |
| :- | :- | :- |
| the device fan-out's wait | await | join |
""")
VOCABULARY_FIXTURE = r"""### Vocabulary

| Concept | Word | Refused |
| :- | :- | :- |
| RAM, VRAM or NVMe | residency | home, memory side |
| a fixed-shape collection a verb fills | outputs | landing, lander |
| a callback consuming intermediate results | sink | landing |
| the device fan-out's wait | await | join |
| the nodes a refinement round re-selects | picked | dirty, seam, marked |
| the nodes a walk has met and the ones it still has to expand | visited, frontier | met, seen, queue |
| device row storage | flat matrix, flat column | plane |
| a sharded index's shard and the thread it claims | shard, thread | pool, seat |
| the work a shard hands out | partition | deal, landed |
| who owns what a call reads | owner | lent, lend, lends, lending, lender |
| what a call reads and keeps | the caller allocates | borrow, borrowed, borrows, borrowing |
| how long what a call reads lives | valid until final | loan, loans, loaned, lease, leases, leased |
| a member of a plan, cursor or walk | what it holds | bits, current, state, data, flags |
| a member's lifetime | when it holds it | tmp, scratch, bitset, buffer |
"""
example(accepts = "vocabulary_table", path = "CONTRIBUTING.md", text = VOCABULARY_FIXTURE)

def _abstraction_growth(c):
    changed = c.changed()
    existing = c.files("head", changed)
    net = []
    for pattern in [r"^\s*template\s*<", r"^\s*concept\s"]:
        # A file at HEAD nets its whole count; a new or renamed one counts its added lines alone.
        count = -len(c.grep("head", pattern, existing))
        for path, line, _ in c.grep("proposed", pattern, changed):
            if path in existing or line in c.added(path):
                count += 1
        net.append(count)
    if net[0] > 0 or net[1] > 0:
        print("pre-commit: warning: this commit adds %d templates and %d concepts net" % (net[0], net[1]))
    return []

check("abstraction_growth", _abstraction_growth, trigger = "tree")

def _has_command(c, name):
    found = c.tool(["sh", "-c", "command -v \"$1\" > /dev/null 2>&1", "sh", name])
    return found != None and found[0] == 0

def _mojo_copy_format_clean(c):
    staged = c.changed(["*.mojo"])
    if not staged or not _has_command(c, "pixi") or c.read("worktree", "pixi.toml") == None:
        return []
    verdicts = []
    for path in staged:
        compared = c.tool(["sh", "-c", "copy=$(mktemp -d) && cp \"$1\" \"$copy/copy.mojo\" && " +
                                       "{ pixi run --quiet mojo format --quiet -l 120 \"$copy/copy.mojo\" > /dev/null 2>&1; " +
                                       "cmp -s \"$1\" \"$copy/copy.mojo\"; }; status=$?; rm -rf \"$copy\"; exit $status", "sh", path])
        if compared[0] != 0:
            verdicts.append(c.deny([""], "%s is not mojo-format clean;\n" % path + "            run: pixi run mojo format -l 120 %s" % path))
    return verdicts

check("mojo_format_clean", _mojo_copy_format_clean, trigger = "tree")

PALANTIR_EXPORTS = ["--add-exports", "jdk.compiler/com.sun.tools.javac.api=ALL-UNNAMED", "--add-exports", "jdk.compiler/com.sun.tools.javac.file=ALL-UNNAMED",
                    "--add-exports", "jdk.compiler/com.sun.tools.javac.parser=ALL-UNNAMED", "--add-exports", "jdk.compiler/com.sun.tools.javac.tree=ALL-UNNAMED",
                    "--add-exports", "jdk.compiler/com.sun.tools.javac.util=ALL-UNNAMED"]

def _java_format_clean(c):
    staged = c.changed(["*.java"])
    if not staged:
        return []
    listed = c.tool(["sh", "-c", "ls \"$HOME\"/.gradle/caches/modules-2/files-2.1/com.palantir.javaformat/palantir-java-format/*/*/palantir-java-format-*.jar 2> /dev/null | tail -1"])
    jar = listed[1].rstrip("\n") if listed != None else ""
    if jar == "" or not _has_command(c, "java"):
        return []
    verdicts = []
    for path in staged:
        formatted = c.tool(["java"] + PALANTIR_EXPORTS + ["-cp", jar, "com.palantir.javaformat.java.Main", path])
        if formatted != None and formatted[0] == 0 and formatted[1] != c.read("worktree", path):
            verdicts.append(c.deny([""], "%s is not palantir-java-format clean;\n" % path + "            run: gradle spotlessApply"))
    return verdicts

check("java_format_clean", _java_format_clean, trigger = "tree")

def _prettier_clean(c):
    verdicts = []
    for path in c.changed(["*.ts", "*.js", "*.mjs", "*.cjs"]):
        checked = c.tool(["node_modules/.bin/prettier", "--check", path])
        if checked == None:
            return []
        if checked[0] != 0:
            verdicts.append(c.deny([""], "%s is not prettier clean;\n" % path + "            run: npx prettier --write %s" % path))
    return verdicts

check("prettier_clean", _prettier_clean, trigger = "tree")

def _spotless_clean(c):
    if c.read("worktree", "build.gradle") == None or not c.changed(["*.kt", "*.scala"]):
        return []
    checked = c.tool(["gradle", "--quiet", "--offline", "spotlessCheck"])
    if checked == None or checked[0] == 0:
        return []
    return [c.deny([""], "Kotlin or Scala is not spotless clean;\n" + "            run: gradle spotlessApply")]

check("spotless_clean", _spotless_clean, trigger = "tree")

def _dotnet_format_clean(c):
    if c.read("worktree", "csharp/Cloud.Unum.USearch.sln") == None:
        return []
    staged = c.changed(["*.cs"])
    if not staged:
        return []
    checked = c.tool(["dotnet", "format", "whitespace", "csharp/Cloud.Unum.USearch.sln", "--verify-no-changes", "--no-restore", "--include"] + staged)
    if checked == None or checked[0] == 0:
        return []
    return [c.deny([""], "C# is not `dotnet format` clean;\n" + "            run: dotnet format whitespace csharp/Cloud.Unum.USearch.sln")]

check("dotnet_format_clean", _dotnet_format_clean, trigger = "tree")

def _warps_carry_no_generation(c):
    if not c.added():
        return []
    stepped = []
    in_warp = False
    for number, line in _hit_texts(c, ["warp", "step", "close"]):
        if c.has("warp", number):
            in_warp = True
        if in_warp and c.has("step", number):
            stepped.append("%d: %s" % (number, line))
        if c.has("close", number):
            in_warp = False
    if not stepped:
        return []
    return [c.deny(stepped, "%s calls a GPU generation's StringZilla step inside a warp type; a warp carries vendor and\n" % c.path() +
                            "            width only, and the generation's scan kit beside it calls the step:")]

check("warps_carry_no_generation", _warps_carry_no_generation, paths = ["*/vram_*_device.cuh", "*/vram_*_device.hip"], view = "code",
      when = "always", patterns = {
    "warp": r"struct [a-z_]*warp[a-z_]* [{]|struct hip_warp",
    "step": r"sz_[a-z0-9_]+_(ampere|hopper|blackwell[a-z]*|cdna[0-9])_\(",
    "close": r"^\};",
})
example(rejects = "warps_carry_no_generation", path = "include/@project_include_prefix@/vram_probe_device.cuh",
        text = source_file("include/@project_include_prefix@/vram_probe_device.cuh", r"""struct probe_warp_t {
    static __device__ unsigned sum(unsigned value) { return sz_u32_lanes_sum_ampere_(value); }
};
"""))
example(accepts = "warps_carry_no_generation", path = "include/@project_include_prefix@/vram_probe_device.cuh",
        text = source_file("include/@project_include_prefix@/vram_probe_device.cuh", r"""struct probe_warp_t {
    static __device__ unsigned shuffle(unsigned value, unsigned lane) { return __shfl_sync(~0u, value, lane); }
};
struct ampere_probe_scan_t {
    static __device__ unsigned warp_sum(unsigned value) { return sz_u32_lanes_sum_ampere_(value); }
};
"""))

NEW_LOCKS = r"\bstd::(recursive_|timed_|recursive_timed_|shared_|shared_timed_)?mutex\b|#\s*include\s*<shared_mutex>|\bfu::spin_mutex_t\b|\bspin_shared_mutex|\bos_unfair_lock|\bpthread_mutex|\bPyMutex"

def _new_mutexes(c):
    path = c.path()
    if not re.search("[Tt]est", path) and (path.startswith("python/") or path.startswith("cpp/")):
        return []
    keys = ["lock"]
    if c.hits("include") and not re.search(r"\bfair_mutex(_t\b|<)", c.read("proposed", path) or ""):
        keys.append("include")
    commented = any([path.endswith(glob[1:]) for glob in C_COMMENTED])
    hits = [hit for hit in c.hits(keys) if commented or not c.has("note", hit.line)]
    if not hits:
        return []
    return [c.deny(hits, "%s adds a lock other than fu::fair_mutex_t from <forkunion/locks.hpp>; ask first, or protect\n" % c.path() +
                         "            the state by ownership, an atomic protocol or fu::fair_mutex_t:")]

check("new_mutexes", _new_mutexes, view = "code", unless = ["note"],
      patterns = {"lock": NEW_LOCKS, "include": r"#\s*include\s*<mutex>", "note": r"^\s*(\*|/\*|//)"},
      paths = within(["include", "src", "cpp", "c", "python"], [".h", ".hpp", ".c", ".cpp", ".cc", ".cxx", ".cu", ".cuh", ".hip", ".m", ".mm"]))
example(rejects = "new_mutexes", path = "include/@project_include_prefix@/probe.hpp",
        text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline void probe() noexcept {
    std::mutex guard;
}
"""))
example(rejects = "new_mutexes", path = "src/probe.hpp", text = source_file("src/probe.hpp", r"""inline void probe() noexcept {
    fu::spin_mutex_t guard;
}
"""))
example(rejects = "new_mutexes", path = "src/probe.c", text = source_file("src/probe.c", r"""void probe(void) {
    os_unfair_lock guard = OS_UNFAIR_LOCK_INIT;
}
"""))
example(accepts = "new_mutexes", path = "include/@project_include_prefix@/probe.hpp",
        text = source_file("include/@project_include_prefix@/probe.hpp", r"""#include <mutex>

inline void probe(fu::fair_mutex_t &guard, fu::fair_mutex<fu::standard_yield_t> &other) noexcept {
    guard.unlock();
    other.unlock();
}
"""))
example(accepts = "new_mutexes", path = "include/@project_include_prefix@/probe.hpp",
        text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline int probe(int &count) noexcept {
    // One owner, not a std::mutex, keeps this count consistent.
    return ++count;
}
"""))

FREE_IO = r"(^|[^A-Za-z0-9_])(make_call_queues|unmount|flush|persist|open_queue[A-Za-z0-9_]*|open_ring[A-Za-z0-9_]*)\s*\("

def _free_io_absent(c):
    io = []
    inside = False
    depth = 0
    opened = False
    for number, line in _hit_texts(c, ["io", "walk"]):
        if not inside and re.search(r"(^|[^A-Za-z0-9_])[A-Za-z0-9_]*_free\s*\(", line) and not re.search(r";\s*$", line):
            inside = True
            depth = 0
            opened = False
        if inside:
            opening = line.count("{")
            depth += opening - line.count("}")
            if opening:
                opened = True
            if c.is_added(number) and re.search(FREE_IO, line):
                io.append("line %d: %s" % (number, line))
            if opened and depth <= 0:
                inside = False
    if not io:
        return []
    return [c.deny(io, "%s does I/O inside a free; a free waits for the calls naming its handle and releases\n" % c.path() +
                       "            memory, and durability comes only from the flush verb:")]

check("free_io_absent", _free_io_absent, paths = within(["src"], [".h", ".hpp", ".c", ".cpp", ".cu", ".cuh", ".hip"]),
      unless = ["walk"], patterns = {"io": FREE_IO, "walk": r"[{}]|_free\s*\("})
example(rejects = "free_io_absent", path = "src/probe.cpp",
        text = source_file("src/probe.cpp", r"""void probe_free(probe_t& probe) noexcept {
    probe.flush();
}
"""))
example(rejects = "free_io_absent", path = "src/probe.cpp",
        text = source_file("src/probe.cpp", r"""void probe_free(probe_state_t& state) noexcept {
    state.image.persist();
}
"""))
example(accepts = "free_io_absent", path = "src/probe.cpp",
        text = source_file("src/probe.cpp", r"""void probe_flush(probe_t& probe) noexcept {
    probe.flush();
}
"""))

check("layout_asserts_absent", paths = ["rust/*.rs", "mojo/*.mojo", "zig/*.zig", "swift/*.swift", "csharp/*.cs", "java/*.java", "golang/*.go"],
      view = "prose", patterns = {
    "layout": r"(size_of::<|size_of\[|offset_of!|unsafe\.(Sizeof|Offsetof)|@sizeOf|@offsetOf|MemoryLayout<|Marshal\.(SizeOf|OffsetOf))",
    "assert": "assert|==",
}, message = "{path} asserts a struct's layout; tests never restate what the compiler already pins,\n" +
             "            and mirrors are checked field by field in review:")
example(rejects = "layout_asserts_absent", path = "rust/probe.rs",
        text = source_file("rust/probe.rs", "const _: () = assert!(core::mem::offset_of!(Probe, count) == 8);\n"))
example(accepts = "layout_asserts_absent", path = "rust/probe.rs",
        text = source_file("rust/probe.rs", r"""/// Bytes across `rows` single-precision scalars.
pub fn probe_stride(rows: usize) -> usize {
    rows * core::mem::size_of::<f32>()
}
"""))
example(accepts = "layout_asserts_absent", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""/** Whether @p relation is the C relation that keeps the entries a query is visible to. */
inline bool probe(relation_t relation) { return relation == relation_t::seen_k; }
"""))

def _comment_only_diffs(c):
    before = c.read("head", c.path())
    if before == None:
        return []
    squeezed = lambda lines: "".join(lines).replace(" ", "").replace("\t", "")
    head_lines = before.split("\n")
    if head_lines and head_lines[-1] == "":
        head_lines.pop()
    if squeezed(blank(head_lines, "comments")) == squeezed(c.lines(view = "code")):
        print("pre-commit: warning: %s changes only whitespace and comments; a wave never re-wraps or rewords comments it does not otherwise touch" % c.path())
    return []

check("warn_comment_only_diffs", _comment_only_diffs, trigger = "staged", paths = C_COMMENTED)
example(warns = "warn_comment_only_diffs", path = "include/usearch/probe.h", head = source_file("include/usearch/probe.h", "int settled(void);\n"),
        text = source_file("include/usearch/probe.h", "int settled(void);\n").replace("One staged fixture for one rule.", "One staged fixture, edited."))

def _struct_fields(text):
    """Each `typedef struct` of a C header by name, with its lines past comments and blank lines."""
    fields = {}
    name = ""
    for line in (text or "").split("\n"):
        if re.match(r"typedef struct [A-Za-z_][A-Za-z0-9_]* \{", line):
            name = line.split()[2]
            fields[name] = []
        if name != "" and not re.match(r"\s*($|//|/\*|\*)", line):
            fields[name].append(line)
        if name != "" and line.startswith("}"):
            name = ""
    return fields

def _struct_mirrors_staged(c):
    staged = c.changed()
    missing = ""
    for header in c.changed(["c/%s/*.h" % c.setting("project_include_prefix")]):
        before = c.read("head", header)
        if before == None:
            continue
        previous = _struct_fields(before)
        current = _struct_fields(c.read("proposed", header))
        for name in sorted(current.keys()):
            if current[name] == previous.get(name):
                continue
            pattern = r"(struct|class)\s+" + name + r"([^A-Za-z0-9_]|$)|" + name + r"\s*=\s*extern\s+struct"
            mirrors = []
            for found in c.grep("proposed", pattern, ["rust/*", "mojo/*", "zig/*", "csharp/*", "java/*", "swift/*"]):
                if not found[0] in mirrors and not found[0] in staged:
                    mirrors.append(found[0])
                    missing += "\n    %s struct %s: %s" % (header, name, found[0])
    if missing == "":
        return []
    return [c.deny(missing, "c/usearch changes a struct without the bindings that lay it out by hand; stage each binding named\n" +
                            "            beside its header and struct, checked field by field:")]

check("struct_mirrors_staged", _struct_mirrors_staged, trigger = "tree")
example(rejects = "struct_mirrors_staged", path = "c/usearch/probe.h",
        head = {"c/usearch/probe.h": source_file("c/usearch/probe.h", "typedef struct usearch_probe_t {\n    int count;\n} usearch_probe_t;\n"),
                "rust/probe.rs": "pub struct usearch_probe_t {\n    pub count: i32,\n}\n"},
        text = source_file("c/usearch/probe.h", "typedef struct usearch_probe_t {\n    int count;\n    int depth;\n} usearch_probe_t;\n"),
        files = {"rust/probe.rs": "pub struct usearch_probe_t {\n    pub count: i32,\n}\n"})
example(accepts = "struct_mirrors_staged", path = "c/usearch/probe.h",
        head = {"c/usearch/probe.h": source_file("c/usearch/probe.h", "typedef struct usearch_probe_t {\n    int count;\n} usearch_probe_t;\n"),
                "rust/probe.rs": source_file("rust/probe.rs", "/// Mirrors `usearch_probe_t`.\n#[repr(C)]\npub struct usearch_probe_t {\n    pub count: i32,\n}\n")},
        text = source_file("c/usearch/probe.h", "typedef struct usearch_probe_t {\n    int count;\n    int depth;\n} usearch_probe_t;\n"),
        files = {"rust/probe.rs": source_file("rust/probe.rs", "/// Mirrors `usearch_probe_t`.\n#[repr(C)]\npub struct usearch_probe_t {\n" +
                                                                "    pub count: i32,\n    pub depth: i32,\n}\n")})

SHAPE_DECLARATION = r"^\s*(expected<[^()]*>|status_t|std::size_t)\s+(search|search_if|multiply|multiply_if|maxsim|maxsim_if|attend|" + \
                    r"insert|plan_insert|plan_refine|refine|health|count|contains|get)\("
SHAPE_RUNNER = r"(^|[^A-Za-z0-9_])(nvme_traversal_context_t|traversal_context_t|row_executor_t|executor_t)([^A-Za-z0-9_]|$)"
SHAPE_SINK = r"[A-Za-z0-9_]*sink[A-Za-z0-9_]*(<[^<>]*>)?( auto)?"

# Each level's headers, the struct declaring its verbs, and the residencies a Kept Asymmetries row names it by.
DENSE_SHAPE_HEADERS = [
    ["include/usearch/dense/ram_index.hpp", "ram_index", ["RAM"]],
    ["include/usearch/dense/nvme_index.hpp", "nvme_index", ["NVMe"]],
    ["include/usearch/dense/vram_index.hpp", "vram_shard_core", ["NVIDIA", "AMD"]],
    ["include/usearch/dense/vram_nvidia_index.hpp", "vram_nvidia_index", ["NVIDIA"]],
    ["include/usearch/dense/vram_amd_index.hpp", "vram_amd_index", ["AMD"]],
    ["include/usearch/dense/vram_apple_index.hpp", "vram_apple_index", ["Apple"]],
]
SHARDED_SHAPE_HEADERS = [
    ["include/usearch/dense/ram_indexes.hpp", "ram_indexes", ["RAM"]],
    ["include/usearch/dense/nvme_indexes.hpp", "nvme_indexes", ["NVMe"]],
    ["include/usearch/dense/vram_nvidia_indexes.hpp", "vram_nvidia_indexes", ["NVIDIA"]],
    ["include/usearch/dense/vram_amd_indexes.hpp", "vram_amd_indexes", ["AMD"]],
    ["include/usearch/dense/vram_apple_indexes.hpp", "vram_apple_indexes", ["Apple"]],
]

def _shape_split(text, separator):
    """`text` cut at each `separator` outside its brackets."""
    pieces = [""]
    depth = 0
    for token in re.findall(r"[<>(){}\[\],=]|[^<>(){}\[\],=]+", text):
        if token in ["<", "(", "{", "["]:
            depth += 1
        elif token in [">", ")", "}", "]"]:
            depth -= 1
        if token == separator and depth == 0:
            pieces.append("")
        else:
            pieces[-1] += token
    return pieces

def _shape_parameter(text):
    """One parameter as `type name = default`, the runner and sink types named by their role alone."""
    # Attributes such as `[[maybe_unused]]` sit on a body detail, not on the shape.
    pieces = _shape_split(re.sub(r"\[\[[^\]]*\]\]", "", text), "=")
    declarator = re.sub(r",\s*", ", ", re.sub(r"\s+([&*>,])", r"\1", re.sub(r"<\s+", "<", re.sub(r"\s+", " ", pieces[0].strip()))))
    named = re.match(r"(.*[ &*>])([A-Za-z_][A-Za-z0-9_]*)$", declarator)
    kind, name = declarator, ""
    if named and not named.group(2) in ["const", "volatile"]:
        kind, name = named.group(1).strip(), named.group(2)
    kind = re.sub(SHAPE_SINK, "SINK", re.sub(SHAPE_RUNNER, r"\1RUNNER\3", kind))
    if re.fullmatch(r"RUNNER( const)?&", kind):
        name = "runner"
    shown = kind + (" " + name if name else "")
    if len(pieces) > 1:
        shown += " = " + re.sub(r"\s+", " ", "=".join(pieces[1:]).strip())
    return [kind, shown]

def _shape_declarations(text, owner):
    """The public declarations of the compared verbs in struct `owner` and its public nested structs.

    Answers the nested paths it found, `""` for `owner` itself, and each declaration as
    `[nested path, verb, first parameter type, signature]`.
    """
    lines = blank(blank(text.split("\n"), "comments"), "literals")
    owners = {}
    found = []
    stack = []
    depth = 0
    for number in range(len(lines)):
        line = lines[number]
        member = stack and depth == stack[-1][1]
        public = member and all([entry[2] for entry in stack])
        opened = re.match(r"\s*(template\s*<.*>\s*)?(class|struct)\s+(alignas\([^)]*\)\s+)?([A-Za-z_][A-Za-z0-9_]*)[^;]*\{", line)
        if opened and (member or (not stack and not owners and opened.group(4) == owner)):
            path = "" if not stack else (stack[-1][0] + "::" if stack[-1][0] else "") + opened.group(4)
            stack.append([path, depth + 1, opened.group(2) == "struct"])
            if all([entry[2] for entry in stack]):
                owners[path] = True
        elif member and re.match(r"\s*(public|private|protected)\s*:([^:]|$)", line):
            stack[-1][2] = line.strip().startswith("public")
        elif public and re.match(SHAPE_DECLARATION, line):
            joined = ""
            for extra in lines[number:number + 40]:
                joined += " " + extra.strip()
                if joined.count("(") <= joined.count(")"):
                    break
            verb = re.match(SHAPE_DECLARATION, joined.strip()).group(2)
            inside, tail, depth_of = "", "", 1
            for token in re.findall(r"[()]|[^()]+", joined[joined.find("(") + 1:]):
                if depth_of == 0:
                    tail += token
                    continue
                depth_of += 1 if token == "(" else -1 if token == ")" else 0
                if depth_of > 0:
                    inside += token
            parameters = [_shape_parameter(piece) for piece in _shape_split(inside, ",") if piece.strip()]
            constant = " const" if re.match(r"\s*const([^A-Za-z0-9_]|$)", tail) else ""
            first = parameters[0][0] if parameters else ""
            found.append([stack[-1][0], verb, first, verb + "(" + ", ".join([entry[1] for entry in parameters]) + ")" + constant])
        depth += line.count("{") - line.count("}")
        for _ in range(len(stack)):
            if depth >= stack[-1][1]:
                break
            stack.pop()
    return [owners, found]

def _kept_asymmetries(text):
    """The `level|verb|residency` triples CONTRIBUTING.md's Kept Asymmetries table lets differ or go absent.

    A verb written as `count(key_t const&)` names only its overloads taking that first parameter.
    """
    kept = {}
    inside = False
    for line in (text or "").split("\n"):
        if line.startswith("#"):
            inside = line.startswith("### Kept Asymmetries")
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")] if inside and line.startswith("|") else []
        # Only a row whose verb cell lists verbs alone exempts them; a row naming a behaviour leaves the shapes compared.
        verbs = r"`[a-z_]+(?:\([^()`]*\))?`"
        if len(cells) < 2 or not re.fullmatch(r"((single-shard|sharded) )?" + verbs + "((,| and|, and) " + verbs + ")*", cells[0]):
            continue
        levels = [cells[0].split(" ")[0]] if cells[0].startswith("s") else ["single-shard", "sharded"]
        residencies = re.findall(r"RAM|NVMe|NVIDIA|AMD|Apple", cells[1].replace("GPUs", "NVIDIA, AMD, Apple"))
        for level in levels:
            for verb in re.findall(r"`([a-z_]+(?:\([^()`]*\))?)`", cells[0]):
                for residency in residencies:
                    kept[level + "|" + verb + "|" + residency] = True
    return kept

def _verb_shapes(c, headers, level):
    if not c.changed([entry[0] for entry in headers] + ["CONTRIBUTING.md"]):
        return []
    kept = _kept_asymmetries(c.read("proposed", "CONTRIBUTING.md"))
    owners = {}
    declared = {}
    for path, owner, _ in headers:
        text = c.read("proposed", path)
        if text == None:
            continue
        owners[path], found = _shape_declarations(text, owner)
        for nested, verb, first, signature in found:
            key = nested + "|" + verb + "|" + first
            declared.setdefault(key, {}).setdefault(path, []).append(signature)
    problems = ""
    for key in sorted(declared.keys()):
        nested, verb, first = key.split("|")
        forms = {}
        absent = []
        for path, _, residencies in headers:
            if not path in owners or any([kept.get(level + "|" + verb + "|" + residency) or
                                          kept.get(level + "|" + verb + "(" + first + ")|" + residency) for residency in residencies]):
                continue
            name = path.split("/")[-1]
            if path in declared[key]:
                # Overloads told apart only by `requires` clauses print alike, so each signature counts once.
                forms.setdefault("; ".join(sorted({signature: True for signature in declared[key][path]}.keys())), []).append(name)
            elif nested in owners[path]:
                absent.append(name)
        # A key only exempted residencies declare is theirs alone, so the others lack nothing.
        if not forms or (len(forms) < 2 and not absent):
            continue
        problems += "\n    %s%s(%s, ...):" % (nested + "::" if nested else "", verb, first)
        for form in sorted(forms.keys(), key = lambda form: -len(forms[form])):
            problems += "\n        %s: %s" % (", ".join(forms[form]), form)
        if absent:
            problems += "\n        %s: absent" % ", ".join(absent)
    if problems == "":
        return []
    return [c.deny(problems, "the %s dense verbs differ across residencies; give each the shape the others declare, or list the\n" % level +
                             "            verb and residency in CONTRIBUTING.md's Kept Asymmetries table with its reason:")]

check("dense_verb_shapes", lambda c: _verb_shapes(c, DENSE_SHAPE_HEADERS, "single-shard"), trigger = "tree")
check("sharded_verb_shapes", lambda c: _verb_shapes(c, SHARDED_SHAPE_HEADERS, "sharded"), trigger = "tree")
RAM_SHAPES_FIXTURE = source_file("include/usearch/dense/ram_index.hpp", r"""template <typename scalar_type_>
struct ram_index {
    expected<search_result_t> search(rows_view_t queries, nk::matrix_span<node_id_t> node_ids,
                                     nk::matrix_span<distance_t> distances, std::span<u32_t> counts,
                                     search_config_t config, traversal_context_t& context,
                                     completion_t completion = completion_t::blocking_k) noexcept;
    expected<insert_result_t> insert(keys_view_t keys, rows_view_t new_rows, node_ids_span_t node_ids,
                                     insert_config_t config, traversal_context_t& context) noexcept;

  private:
    expected<search_result_t> search(vector_view_t query, traversal_context_t& context) noexcept;
};
""")
NVIDIA_SHAPES_FIXTURE = source_file("include/usearch/dense/vram_nvidia_index.hpp", r"""template <typename scalar_type_>
struct vram_nvidia_index {
    expected<search_result_t> search(rows_view_t queries, nk::matrix_span<node_id_t> node_ids,
                                     nk::matrix_span<distance_t> distances, std::span<u32_t> counts,
                                     search_config_t config, traversal_context_t& context,
                                     completion_t completion = completion_t::blocking_k) noexcept;
    expected<insert_result_t> insert(keys_view_t keys, rows_view_t new_rows, node_ids_span_t node_ids,
                                     insert_config_t config, traversal_context_t& context) noexcept;
};
""")
NVME_SHAPES_FIXTURE = source_file("include/usearch/dense/nvme_index.hpp", r"""template <typename scalar_type_>
struct nvme_index {
    expected<search_result_t> search(rows_view_t queries, nk::matrix_span<node_id_t> node_ids,
                                     nk::matrix_span<distance_t> distances, std::span<u32_t> counts,
                                     search_config_t config, executor_t& executor,
                                     completion_t completion = completion_t::blocking_k) noexcept;
};
""")
RAM_SHARDED_SHAPES_FIXTURE = source_file("include/usearch/dense/ram_indexes.hpp", r"""template <typename key_type_>
struct ram_indexes {
    template <typename score_type_>
    expected<search_result_t> search(rows_view_t queries, ranked_matches_span<key_t, score_type_> matches,
                                     search_config_t config, executor_t& executor, traversals_t traversals,
                                     ranked_hints_view<key_t> hints = {}) noexcept;
};
""")
KEPT_ASYMMETRIES_FIXTURE = VOCABULARY_FIXTURE + r"""
### Kept Asymmetries

| Verb | Residency | Reason |
| :- | :- | :- |
| `insert`, `plan_insert` | NVMe | read-only; rewrites go out of place |
"""

example(rejects = "dense_verb_shapes", path = "include/usearch/dense/vram_nvidia_index.hpp",
        head = {"include/usearch/dense/ram_index.hpp": RAM_SHAPES_FIXTURE},
        text = NVIDIA_SHAPES_FIXTURE.replace("search_config_t config, traversal_context_t& context,",
                                             "traversal_context_t& context, search_config_t config,"),
        files = {"include/usearch/dense/ram_index.hpp": RAM_SHAPES_FIXTURE})
example(accepts = "dense_verb_shapes", path = "include/usearch/dense/vram_nvidia_index.hpp",
        head = {"include/usearch/dense/ram_index.hpp": RAM_SHAPES_FIXTURE}, text = NVIDIA_SHAPES_FIXTURE,
        files = {"include/usearch/dense/ram_index.hpp": RAM_SHAPES_FIXTURE})
example(accepts = "dense_verb_shapes", path = "include/usearch/dense/vram_nvidia_index.hpp",
        head = {"include/usearch/dense/ram_index.hpp": RAM_SHAPES_FIXTURE},
        text = NVIDIA_SHAPES_FIXTURE.replace("search_config_t config, traversal_context_t& context,",
                                             "[[maybe_unused]] search_config_t config, traversal_context_t& context,"),
        files = {"include/usearch/dense/ram_index.hpp": RAM_SHAPES_FIXTURE})
example(accepts = "dense_verb_shapes", path = "include/usearch/dense/vram_nvidia_index.hpp",
        head = {"include/usearch/dense/ram_index.hpp": RAM_SHAPES_FIXTURE},
        text = NVIDIA_SHAPES_FIXTURE.replace("};\n", """    expected<insert_result_t> insert(keys_view_t keys, rows_view_t new_rows, node_ids_span_t node_ids,
                                     insert_config_t config, traversal_context_t& context) noexcept;
};
"""),
        files = {"include/usearch/dense/ram_index.hpp": RAM_SHAPES_FIXTURE})
example(accepts = "dense_verb_shapes", path = "include/usearch/dense/nvme_index.hpp",
        head = {"include/usearch/dense/ram_index.hpp": RAM_SHAPES_FIXTURE, "CONTRIBUTING.md": KEPT_ASYMMETRIES_FIXTURE},
        text = NVME_SHAPES_FIXTURE,
        files = {"include/usearch/dense/ram_index.hpp": RAM_SHAPES_FIXTURE, "CONTRIBUTING.md": KEPT_ASYMMETRIES_FIXTURE})
example(rejects = "dense_verb_shapes", path = "include/usearch/dense/nvme_index.hpp",
        head = {"include/usearch/dense/ram_index.hpp": RAM_SHAPES_FIXTURE}, text = NVME_SHAPES_FIXTURE,
        files = {"include/usearch/dense/ram_index.hpp": RAM_SHAPES_FIXTURE})
example(rejects = "sharded_verb_shapes", path = "include/usearch/dense/nvme_indexes.hpp",
        head = {"include/usearch/dense/ram_indexes.hpp": RAM_SHARDED_SHAPES_FIXTURE},
        text = source_file("include/usearch/dense/nvme_indexes.hpp", r"""template <typename key_type_>
struct nvme_indexes {
    template <typename score_type_>
    expected<search_result_t> search(rows_view_t queries, ranked_matches_span<key_t, score_type_> matches,
                                     search_config_t config, executor_t& executor, std::span<u64_t> latencies = {},
                                     ranked_hints_view<key_t> hints = {}) noexcept;
};
"""),
        files = {"include/usearch/dense/ram_indexes.hpp": RAM_SHARDED_SHAPES_FIXTURE})

RAM_HEALTH_FIXTURE = source_file("include/usearch/dense/ram_index.hpp", r"""template <typename scalar_type_>
struct ram_index {
    expected<reachability_t> health() const noexcept;
};
""")
RAM_KEYED_FIXTURE = source_file("include/usearch/dense/ram_indexes.hpp", r"""template <typename key_type_>
struct ram_indexes {
    std::size_t count(key_t const& key) const noexcept;
    status_t count(std::span<key_t const> keys, std::span<std::size_t> entries, executor_t& executor) const noexcept;
};
""")
KEPT_FORMS_FIXTURE = VOCABULARY_FIXTURE + r"""
### Kept Asymmetries

| Verb | Residency | Reason |
| :- | :- | :- |
| single-shard `health` | RAM | its audit state lives in the plan |
| sharded `count(key_t const&)` | NVMe | every probe confirms on the media through the executor |
"""

example(accepts = "dense_verb_shapes", path = "include/usearch/dense/vram_nvidia_index.hpp",
        head = {"include/usearch/dense/ram_index.hpp": RAM_HEALTH_FIXTURE, "CONTRIBUTING.md": KEPT_FORMS_FIXTURE},
        text = source_file("include/usearch/dense/vram_nvidia_index.hpp", r"""template <typename scalar_type_>
struct vram_nvidia_index {
    expected<reachability_t> health(traversal_context_t& context) const noexcept;
};
"""),
        files = {"include/usearch/dense/ram_index.hpp": RAM_HEALTH_FIXTURE, "CONTRIBUTING.md": KEPT_FORMS_FIXTURE})
example(accepts = "sharded_verb_shapes", path = "include/usearch/dense/nvme_indexes.hpp",
        head = {"include/usearch/dense/ram_indexes.hpp": RAM_KEYED_FIXTURE, "CONTRIBUTING.md": KEPT_FORMS_FIXTURE},
        text = source_file("include/usearch/dense/nvme_indexes.hpp", r"""template <typename key_type_>
struct nvme_indexes {
    status_t count(std::span<key_t const> keys, std::span<std::size_t> entries, executor_t& executor) const noexcept;
};
"""),
        files = {"include/usearch/dense/ram_indexes.hpp": RAM_KEYED_FIXTURE, "CONTRIBUTING.md": KEPT_FORMS_FIXTURE})
example(rejects = "sharded_verb_shapes", path = "include/usearch/dense/nvme_indexes.hpp",
        head = {"include/usearch/dense/ram_indexes.hpp": RAM_KEYED_FIXTURE, "CONTRIBUTING.md": KEPT_FORMS_FIXTURE},
        text = source_file("include/usearch/dense/nvme_indexes.hpp", r"""template <typename key_type_>
struct nvme_indexes {
    std::size_t count(key_t const& key) const noexcept;
};
"""),
        files = {"include/usearch/dense/ram_indexes.hpp": RAM_KEYED_FIXTURE, "CONTRIBUTING.md": KEPT_FORMS_FIXTURE})

# Examples of the shared checks whose verdicts this project's settings shape.

def _release_files(version, edited = {}):
    """The version sites a release commit stages, with `edited` replacing some of them."""
    major, minor, patch = version.split("-")[0].split(".")
    files = {
        "VERSION": version + "\n",
        "package.json": "{\n  \"name\": \"usearch\",\n  \"version\": \"%s\",\n}\n" % version,
        "Cargo.toml": "[package]\nname = \"usearch\"\nversion = \"%s\"\n" % version,
        "pixi.toml": "[workspace]\nversion = \"%s\"\n\n[package]\nversion = \"%s\"\n" % (version, version),
        "mojo/pixi.toml": "[package]\nversion = \"%s\"\n" % version,
        "build.zig.zon": ".{\n    .version = \"%s\",\n}\n" % version,
        "java/README.md": "def usearchVersion = '%s'\nimplementation name: 'usearch', version: '%s', ext: 'jar'\n" % (version, version),
        "csharp/nuget/nuget-package.props": "<Project>\n    <Version Condition=\"'$(Version)' == ''\">%s</Version>\n</Project>\n" % version,
        "Package.swift": "let release = \"https://github.com/unum-cloud/USearch/releases/download/v%s\"\n" % version,
        "c/usearch/types.h": "#define USEARCH_VERSION_MAJOR %s\n#define USEARCH_VERSION_MINOR %s\n#define USEARCH_VERSION_PATCH %s\n" % (major, minor, patch),
    }
    files.update(edited)
    return files

example(accepts = "message_release", message = "Release: v3.1.0-rc.9\n", files = _release_files("3.1.0-rc.9"))
example(rejects = "message_release", message = "Release: v3.1.0-rc.9\n",
        files = _release_files("3.1.0-rc.9", {"build.zig.zon": ".{\n    .version = \"3.1.0-rc.8\",\n}\n"}))
example(rejects = "message_release", message = "Release: v3.1.0-rc.9\n",
        files = _release_files("3.1.0-rc.9", {"pixi.toml": "[workspace]\nversion = \"3.1.0-rc.9\"\n\n[package]\nversion = \"3.1.0-rc.8\"\n"}))
example(rejects = "message_release", message = "Release: v3.1.0\n",
        files = _release_files("3.1.0", {"c/usearch/types.h": "#define USEARCH_VERSION_MAJOR 3\n#define USEARCH_VERSION_MINOR 0\n#define USEARCH_VERSION_PATCH 0\n"}))
example(rejects = "message_subject", message = "Make: Bump the version\n", files = _release_files("3.1.0"))
example(rejects = "harness_library_qualified", path = "test/dense/probe.cpp",
        text = source_file("test/dense/probe.cpp", r"""namespace unum::usearch::test::dense {
us::dense::index_t index;
} // namespace unum::usearch::test::dense
"""))
example(accepts = "harness_library_qualified", path = "test/dense/probe.cpp",
        text = source_file("test/dense/probe.cpp", r"""namespace unum::usearch::test::dense {
index_t index;
} // namespace unum::usearch::test::dense
"""))
example(rejects = "test_bodies_quiet", path = "test/probe.cpp",
        text = source_file("test/probe.cpp", "void test_probe() { fmt::println(\"probe passed\"); }\n"))
example(accepts = "test_bodies_quiet", path = "test/probe.cpp",
        text = source_file("test/probe.cpp", "void test_probe() { fmt::println(stderr, \"probe failed\"); }\n"))
example(rejects = "cmake_string_surgery", path = "CMakeLists.txt", text = "string(REPLACE \"a\" \"b\" probe_name_ \"${probe_source_}\")\n")
example(accepts = "cmake_string_surgery", path = "CMakeLists.txt",
        text = "usearch_dense_dtype_sources(probe BF16 probe_bf16.cpp F16 probe_f16.cpp)\n")
example(rejects = "identifier_words", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline void probe(int join_count) {}\n"))
example(rejects = "identifier_words", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline void probe(int lent_count) {}\n"))
example(accepts = "identifier_words", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline void probe(BorrowedFd descriptor) {}\n"))
example(accepts = "identifier_words", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", "inline void probe(fu::pool_t &threads, fu_pool_t created, fu::dummy_pool_t &inline_threads) noexcept {}\n"))
example(rejects = "identifier_words", path = "swift/Probe.swift", text = source_file("swift/Probe.swift", "let lentDevices: [Int] = []\n"))
example(rejects = "identifier_words", path = "python/probe.py", text = source_file("python/probe.py", r"""
def probe(checkpoint_borrow: int) -> int:
    return checkpoint_borrow
"""))
example(accepts = "identifier_words", path = "python/probe.py",
        text = source_file("python/probe.py", "\ndef probe(count: int) -> int:\n    \"\"\"Returns the count; nothing is lent.\"\"\"\n    return count  # nothing borrowed either\n"))
example(accepts = "identifier_words", path = "rust/probe.rs",
        text = source_file("rust/probe.rs", r"""/// The descriptor `raw` names, valid while its owner keeps it open.
pub unsafe fn probe(raw: std::os::fd::RawFd) -> std::os::fd::BorrowedFd<'static> {
    unsafe { std::os::fd::BorrowedFd::borrow_raw(raw) }
}
"""))
example(accepts = "identifier_words", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""/** Awaits the shards it picked, never a join of a dirty pool. */
inline void probe(int await_count, int picked_count) {
    constexpr int quad_lanes_k = 4;
    int simd_lane = quad_lanes_k;
}
"""))
example(accepts = "identifier_words", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""inline void probe() {
    constexpr int every_lane_k = 1;
    int quad_lane = every_lane_k;
    int simdgroup_lanes = quad_lane;
}
"""))
example(accepts = "identifier_words", path = "include/usearch/probe.cuh",
        text = source_file("include/usearch/probe.cuh", "__device__ inline void probe() { int active_lanes = 32; }\n"))
example(accepts = "identifier_words", path = "include/usearch/probe.hpp", head = r"""/**
 *  @file include/usearch/probe.hpp
 *  @author Selftest
 *  @date January 1, 2026
 *  @brief One staged fixture for one rule.
 *
 *  Walks one lane at a time.
 */
#pragma once
""",
        text = r"""/**
 *  @file include/usearch/probe.hpp
 *  @author Selftest
 *  @date January 1, 2026
 *  @brief One staged fixture for one rule.
 *
 *  Walks one lane and then the next lane.
 */
#pragma once
""")
example(rejects = "member_names", path = "include/usearch/probe.hpp", text = source_file("include/usearch/probe.hpp", r"""struct probe_t {
    std::size_t state = 0;
};
"""))
example(accepts = "member_names", path = "include/usearch/probe.hpp", text = source_file("include/usearch/probe.hpp", r"""struct probe_t {
    std::size_t picked_this_round_ = 0;
    growing_bitset_t visited_;
};
"""))
example(rejects = "type_suffixes", path = "include/usearch/probe.hpp",
        text = source_file("include/usearch/probe.hpp", r"""/** Plans one step. */
template <typename scalar_type_>
struct sample_plan {};

/** Half-precision types, judged against an error bound. */
template <typename scalar_type_>
constexpr bool bounded_k = sizeof(scalar_type_) == 2;
"""))
example(accepts = "type_suffixes", path = "javascript/probe.c",
        text = source_file("javascript/probe.c", "static void probe(int value) { (void)value; }\n"))
example(accepts = "type_suffixes", path = "python/probe.c",
        text = source_file("python/probe.c", "static void probe(int value) { (void)value; }\n"))
example(rejects = "binding_prose_width", path = "golang/probe.go",
        text = source_file("golang/probe.go", r"""// Probe counts the nodes in one pass over the whole index and returns them to the caller without taking any locks.
func Probe() {}
"""))
example(accepts = "binding_prose_width", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""use std::fmt;

use numkong::dot;

use usearch::index;
"""))
example(rejects = "rust_use_groups", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""use std::fmt;

use usearch::index;

use numkong::dot;
"""))
example(rejects = "binding_reference_counts_absent", path = "python/probe.c",
        text = source_file("python/probe.c", r"""typedef struct probe_executor_t {
    probe_handle_t handle;
    atomic_size_t arenas;
} probe_executor_t;
"""))

# endregion USearch Rules

def _llvm_cross_files_confine_searches(c):
    text = "\n".join(c.lines(view = "code"))
    fixed = re.search(r"set\(CMAKE_FIND_ROOT_PATH\s+\"?/usr/[a-z0-9_-]+\"?\)", text)
    if not fixed and not re.search(r"set\(CMAKE_SYSTEM_NAME\s+Linux\)", text):
        return []
    if fixed and re.search(r"set\(CMAKE_FIND_ROOT_PATH\s+\"\$\{CMAKE_SYSROOT\}\"\)", text):
        return []
    return [c.deny([1], "%s leaves Clang's searches open to the host; set CMAKE_FIND_ROOT_PATH to \"${CMAKE_SYSROOT}\",\n" % c.path() +
                        "            else to /usr/<triple>, so the `ONLY` find modes have a root to confine them to:")]

# The `ONLY` find modes confine nothing without a root, so a Linux LLVM cross file names its sysroot, else Debian's, and
# any LLVM cross file with a fixed root takes a given sysroot first.
check("llvm_cross_files_confine_searches", _llvm_cross_files_confine_searches, paths = ["cmake/toolchain-*-llvm.cmake"],
      view = "raw")
example(rejects = "llvm_cross_files_confine_searches", path = "cmake/toolchain-probe-llvm.cmake", text = r"""# Probe Linux, compiled by Clang.
#
# ~~~
#   cmake --preset linux_probe_llvm
# ~~~
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
""")
example(accepts = "llvm_cross_files_confine_searches", path = "cmake/toolchain-probe-llvm.cmake", text = r"""# Probe Linux, compiled by Clang.
#
# ~~~
#   cmake --preset linux_probe_llvm
# ~~~
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
if (CMAKE_SYSROOT)
    set(CMAKE_FIND_ROOT_PATH "${CMAKE_SYSROOT}")
else ()
    set(CMAKE_FIND_ROOT_PATH /usr/riscv64-linux-gnu)
endif ()
""")

example(rejects = "llvm_cross_files_confine_searches", path = "cmake/toolchain-probe-mingw-llvm.cmake", text = r"""# Probe Windows, compiled by Clang.
#
# ~~~
#   cmake -D CMAKE_TOOLCHAIN_FILE=cmake/toolchain-probe-mingw-llvm.cmake
# ~~~
set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_FIND_ROOT_PATH /usr/x86_64-w64-mingw32)
""")

example(rejects = "llvm_cross_files_confine_searches", path = "cmake/toolchain-probe-quoted-llvm.cmake", text = r"""# Probe Windows, compiled by Clang.
#
# ~~~
#   cmake -D CMAKE_TOOLCHAIN_FILE=cmake/toolchain-probe-quoted-llvm.cmake
# ~~~
set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_FIND_ROOT_PATH "/usr/x86_64-w64-mingw32")
""")

# A preset that names an install path configures only on hosts laid out as its author's; it names the tool, as
# `clang`, or the standard variable that locates it, as `$env{HIPCXX}` or `$env{ANDROID_NDK_ROOT}`.
check("presets_name_no_install_paths", paths = ["CMakePresets.json"], view = "raw",
      patterns = {"path": r"\"(/(opt|usr|Applications|Library|home|Users)/|[A-Za-z]:[\\\\/])"},
      message = "{path} names an install path; name the tool, or the standard variable that locates it, as\n" +
                "            `$env{HIPCXX}` or `$env{ANDROID_NDK_ROOT}`:")
example(rejects = "presets_name_no_install_paths", path = "CMakePresets.json", text = r"""{
    "cacheVariables": {
        "CMAKE_CXX_COMPILER": "/opt/rocm/llvm/bin/clang++"
    }
}
""")
example(accepts = "presets_name_no_install_paths", path = "CMakePresets.json", text = r"""{
    "cacheVariables": {
        "CMAKE_CXX_COMPILER": "$env{HIPCXX}"
    }
}
""")

# A build or test step that runs a shell script needs a POSIX shell and its tools on every host, which Windows and
# minimal images lack; CMake already runs everywhere the build does, so such a step is a script run with `cmake -P`.
check("build_steps_run_no_shell", paths = ["*CMakeLists.txt", "*.cmake"], view = "code",
      patterns = {"shell": r"([A-Za-z0-9_}]\.sh([^A-Za-z0-9_]|$)|(^|[^A-Za-z0-9_-])(ba|z)?sh\s+-c([^A-Za-z0-9_]|$)|(^|[^A-Za-z0-9_${-])bash([^A-Za-z0-9_-]|$))"},
      message = "{path} runs a shell script in a build or test step; write it as a CMake script and run it with\n" +
                "            `${{CMAKE_COMMAND}} -D NAME=value -P <script>.cmake`:")
example(rejects = "build_steps_run_no_shell", path = "test/CMakeLists.txt", text = r"""add_test(NAME probe_bundles COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/bundles.sh ${PROJECT_BINARY_DIR})
""")
example(rejects = "build_steps_run_no_shell", path = "test/CMakeLists.txt", text = r"""add_test(NAME probe_units COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/units.py)
""")
example(rejects = "build_steps_run_no_shell", path = "test/CMakeLists.txt", text = r"""add_test(NAME probe_units COMMAND /bin/bash ${CMAKE_CURRENT_SOURCE_DIR}/units.py)
""")
example(accepts = "build_steps_run_no_shell", path = "test/CMakeLists.txt", text = r"""add_test(NAME probe_bundles COMMAND "${CMAKE_COMMAND}" -D "BUNDLES=${PROJECT_BINARY_DIR}" -P
                                   "${CMAKE_CURRENT_SOURCE_DIR}/cmake/bundles.cmake")
""")

# QEMU's `rv64,v=true` turns vectors on over a core whose other extensions the kits' probes then misread, so RVV
# runs emulate `max` with a vector length, as `max,vlen=256`.
check("riscv_qemu_cpu_runs_vectors", paths = ["cmake/toolchain-riscv64-*.cmake", "CMakePresets.json", "cmake/*.cmake"],
      view = "code", patterns = {"cpu": r"rv64,v=(true|on)"},
      message = "{path} emulates RVV as `rv64,v=true`; emulate `max` with a vector length, as `max,vlen=256`:")
example(rejects = "riscv_qemu_cpu_runs_vectors", path = "CMakePresets.json", text = r"""{
    "cacheVariables": {
        "RISCV_QEMU_CPU": "rv64,v=true"
    }
}
""")
example(accepts = "riscv_qemu_cpu_runs_vectors", path = "CMakePresets.json", text = r"""{
    "cacheVariables": {
        "RISCV_QEMU_CPU": "max,vlen=256"
    }
}
""")

def _toolchain_files_include_no_project(c):
    prefix = c.setting("project_name").lower() + "_"
    named = [number for number, line in enumerate(c.lines(view = "code"), 1)
             if c.is_added(number) and re.search(r"(^|\s)(include\([^)]*" + prefix + r"|function\s*\(\s*" + prefix + r"|macro\s*\(\s*" + prefix + ")", line)]
    if not named:
        return []
    return [c.deny(named, "%s includes or defines this project's %s helpers; a toolchain file stands alone for any\n" % (c.path(), prefix) +
                          "            project, so its logic lives inline:")]

# Widens `toolchain_files_name_no_project` to the includes and functions a project-named helper brings.
check("toolchain_files_include_no_project", _toolchain_files_include_no_project, paths = ["cmake/toolchain-*.cmake"],
      view = "raw")
example(rejects = "toolchain_files_include_no_project", path = "cmake/toolchain-probe-gnu.cmake", text = r"""# Probe Linux, compiled by GCC.
#
# ~~~
#   cmake --preset linux_probe
# ~~~
set(CMAKE_SYSTEM_NAME Linux)
include("${CMAKE_CURRENT_LIST_DIR}/usearch_cross_gcc.cmake")
""")
