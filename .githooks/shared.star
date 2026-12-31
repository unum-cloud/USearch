# The checks every sibling repository shares, identical in all of them; edit them all together.
#
# Starlark that is also Python 3: no imports, classes, while loops, f-strings, sets or chained comparisons.
# `check(name, run, ...)` registers a check, and `run(c)` returns the verdicts `c.deny(at, message)` makes.
# Every text is the file's bytes, one character each, and `re` matches with ASCII classes, as `LC_ALL=C` did.

C_SOURCES = ["*.c", "*.h", "*.hpp", "*.cpp", "*.cc", "*.cu", "*.cuh", "*.hip", "*.metal"]
C_COMMENTED = C_SOURCES + ["*.pml"]

# Line classes: any comment marker, a documentation line that is `/**`, a docblock body line or `//`, and a docblock
# line alone.
COMMENT_LINE = r"^\s*(\*|/\*|//)"
DOCUMENTATION_LINE = r"^\s*(/\*\*|\*(\s|$)|//)"
DOCBLOCK_LINE = r"^\s*(/\*\*|\*(\s|$))"

def first_index(text, needle):
    """The 1-based position of `needle` in `text`, 0 when absent, as awk's `index` returns."""
    return text.find(needle) + 1

def within(directories, extensions):
    """The globs of files under any of the directories that end in any of the extensions."""
    return [directory + "/*" + extension for directory in directories for extension in extensions]

def source_file(path, body):
    """An `example()` text: `body` behind the file header its language asks for, as every staged source carries one."""
    if path.endswith((".h", ".hpp", ".c", ".cpp", ".cu", ".cuh", ".hip", ".metal")):
        return ("/**\n *  @file %s\n *  @author Selftest\n *  @date January 1, 2026\n *  @brief One staged fixture for one rule.\n" % path +
                " *\n *  The case under test follows.\n */\n#pragma once\n\n" + body.rstrip("\n") + "\n")
    if path.endswith(".go"):
        return "// File: %s\n// Author: Selftest\n// Date: January 1, 2026\n\n" % path + body
    if path.endswith(".rs"):
        return "//! One staged fixture for one rule.\n//!\n//! File: %s\n//! Author: Selftest\n//! Date: January 1, 2026\n\n" % path + body
    if path.endswith((".py", ".pyi")):
        return "\"\"\"One staged fixture for one rule.\n\nFile: %s\nAuthor: Selftest\nDate: January 1, 2026\n\"\"\"\n\n" % path + body
    if path.endswith((".ts", ".mts", ".js", ".mjs", ".cjs", ".swift")):
        return "/**\n *  @file %s\n *  @author Selftest\n *  @date January 1, 2026\n *  @brief One staged fixture for one rule.\n */\n\n" % path + body
    return body

def is_docblock_opener(line):
    return re.match(r"\s*/\*\*", line) != None

def is_comment_closer(line):
    return re.search(r"\*/\s*$", line) != None

def is_empty_comment_line(line):
    return re.match(r"\s*\*\s*$", line) != None

def without_code_spans(text):
    """Collapses every backtick, `<tt>` and `<code>` span to one `C`, so prose checks skip quoted code."""
    text = re.sub("`[^`]*`", "C", text)
    text = re.sub("<tt>[^\x01]*\x01", "C", text.replace("</tt>", "\x01"))
    for _ in range(len(text)):
        start = text.find("<code")
        if start < 0:
            break
        length = text[start:].find("</code>")
        if length < 0:
            break
        text = text[:start] + "C" + text[start + length + 7:]
    return text

def first_word(text):
    """The word that would move up to the previous line: a `@p name` pair, a code span and its tail, or a word."""
    tagged = re.match(r"@(a|b|c|e|p|ref)\s+[^\s]+", text)
    if tagged:
        return tagged.group(0)
    if re.match("`[^`]*`", text):
        return re.match(r"`[^`]*`[^\s]*", text).group(0)
    end = first_index(text, "</tt>")
    if text.startswith("<tt>") and end:
        return text[:end + 4 + len(re.match(r"[^\s]*", text[end + 4:]).group(0))]
    return re.sub(r"\s.*$", "", text, 1)

def paragraph_room(c, held, characters):
    """Reports each held paragraph line that breaks mid-sentence while the next word would still fit.

    `held` lists `[line, body, width]` per paragraph line; the measure is the widest other line, capped at 100.
    """
    reports = []
    for index in range(len(held) - 1):
        if re.search(r"[.:;!?][\])\"`']*$", held[index][1]):
            continue
        if not (c.is_added(held[index][0]) or c.is_added(held[index + 1][0])):
            continue
        measure = 0
        for other in range(len(held)):
            if other != index and held[other][2] > measure:
                measure = held[other][2]
        if measure > 100:
            measure = 100
        word = first_word(held[index + 1][1])
        if held[index][2] + 1 + characters(word) <= measure:
            reports.append("line %d: room for `%s` from the next line" % (held[index][0], word))
    return reports

# region Doxygen Blocks

def _line_at(lines, number):
    """The 1-based line of a file, empty past either end, as an awk array reads a missing element."""
    if number < 1 or number > len(lines):
        return ""
    return lines[number - 1]

def _match_length(pattern, text):
    """The length of the match anchored at the start of `text`, -1 when none, as awk's RLENGTH reports."""
    match = re.match(pattern, text)
    if match == None:
        return -1
    return len(match.group(0))

def added_hit_lines(c, keys):
    """The added lines where any of the keys hit, in order."""
    return [line for line in c.hit_lines(keys) if c.is_added(line)]

def _hit_or_added_lines(c, keys, last):
    """The lines where any of the keys hit, merged in order with the added lines up to `last`."""
    merged = {line: True for line in c.hit_lines(keys)}
    for line in c.added():
        if line <= last:
            merged[line] = True
    return sorted(merged.keys())

def _docblocks(c):
    """Lists `[opener, closer]` per docblock from the `open` and `close` hits, the closer past the end when it never closes."""
    blocks = []
    opener = 0
    for number in c.hit_lines(["open", "close"]):
        if not opener and c.has("open", number):
            opener = number
        if opener and c.has("close", number):
            blocks.append([opener, number])
            opener = 0
    if opener:
        blocks.append([opener, len(c.lines()) + 1])
    return blocks

DOCBLOCK_EDGES = {"open": r"^\s*/\*\*", "close": r"\*/"}

def _docblock_documents_a_declaration(c):
    lines = c.lines()

    def names_no_single_declaration(line):
        return (re.match(r"\s*$", line) != None or re.match(r"\s*\}", line) != None or is_docblock_opener(line) or
                re.match(r"\s*#\s*(pragma|include)", line) != None or
                re.match(r"\s*(extern\s+)?template\s+(class|struct)\s", line) != None or
                re.match(r"\s*static_assert\s*\(", line) != None or
                re.match(r"\s*(inline\s+)?namespace(\s+[A-Za-z_:]*)?\s*\{", line) != None)

    misplaced = []
    for opener, closer in _docblocks(c):
        following = _line_at(lines, closer + 1)
        if (any([c.is_added(line) for line in range(opener, closer + 2)]) and
            not any([c.has("file", line) for line in range(opener, closer + 1)]) and names_no_single_declaration(following)):
            misplaced.append("line %d: docblock above `%s`" % (opener, following))
    if not misplaced:
        return []
    return [c.deny(misplaced, "%s puts a docblock where it documents no single declaration; move it onto the one it\n" % c.path() +
                              "            describes, or make a group note a plain /*  */ block:")]

check("docblock_documents_a_declaration", _docblock_documents_a_declaration, paths = C_COMMENTED, view = "raw", when = "always",
      patterns = dict(DOCBLOCK_EDGES, file = "@file"))
example(rejects = "docblock_documents_a_declaration", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""struct probe_t {
    int value;

    /** Dangling. */
};
"""))
example(rejects = "docblock_documents_a_declaration", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""template <typename value_type_> struct probe {};

/** Instantiations compile every probe. */
template struct probe<int>;
template struct probe<long>;
"""))
example(rejects = "docblock_documents_a_declaration", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""/** Helpers for the probes below. */

inline int probe_once() { return 1; }
"""))
example(accepts = "docblock_documents_a_declaration", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""template <typename value_type_> struct probe {};

/*  Instantiations compile every probe. */
template struct probe<int>;
template struct probe<long>;
"""))
example(accepts = "docblock_documents_a_declaration", path = "include/@project_include_prefix@/probe.h", text = r"""/**
 *  @file include/@project_include_prefix@/probe.h
 *  @author Selftest
 *  @date January 1, 2026
 *  @brief One staged fixture for one rule.
 */

#pragma once

int probe(void);
""")

def _file_header_tag_order(c):
    lines = c.lines()
    last = len(lines)
    path = c.path()
    line = 1
    for _ in range(last):
        if is_docblock_opener(lines[line - 1]):
            break
        line += 1
    header = []
    if line > last:
        header.append("line 1: no header docblock")
    else:
        order = ["file", "author", "date", "brief"]
        seen = 0
        blank = False
        for tagged in range(line, last + 1):
            text = lines[tagged - 1]
            if is_empty_comment_line(text):
                blank = True
            match = re.search(r"@(file|author|date|brief)([^a-z]|$)", text)
            if match:
                tag = re.sub(r"[^a-z]$", "", match.group(0)[1:], 1)
                if tag == "file":
                    named = re.sub(r"\s+$", "", re.sub(r"^.*@file\s*", "", text, 1), 1)
                    if named != path:
                        header.append("line %d: @file names %s, not %s" % (tagged, named, path))
                seen += 1
                if seen <= 4 and tag != order[seen - 1]:
                    header.append("line %d: @%s where @%s belongs" % (tagged, tag, order[seen - 1]))
                if blank:
                    header.append("line %d: @%s sits below a blank line, outside the tag block" % (tagged, tag))
            if "*/" in text:
                break
        if seen < 4:
            header.append("line %d: the header names only %d of @file, @author, @date, @brief" % (line, seen))
    if not header:
        return []
    return [c.deny(header, "%s misorders its file header; write @file, @author, @date, then @brief,\n" % c.path() +
                           "            contiguously, with any prose below them:")]

check("file_header_tag_order", _file_header_tag_order, paths = C_COMMENTED, view = "raw")
example(rejects = "file_header_tag_order", path = "include/@project_include_prefix@/probe.h", text = r"""/**
 *  @brief One staged fixture for one rule.
 *  @file include/@project_include_prefix@/probe.h
 *  @author Selftest
 *  @date January 1, 2026
 */
#pragma once

int probe(void);
""")
example(rejects = "file_header_tag_order", path = "include/@project_include_prefix@/probe.h", text = r"""/**
 *  @file include/@project_include_prefix@/other.h
 *  @author Selftest
 *  @date January 1, 2026
 *  @brief One staged fixture for one rule.
 */
#pragma once

int probe(void);
""")
example(accepts = "file_header_tag_order", path = "include/@project_include_prefix@/probe.h", text = r"""/**
 *  @file include/@project_include_prefix@/probe.h
 *  @author Selftest
 *  @date January 1, 2026
 *  @brief One staged fixture for one rule, with a summary long enough that it has to hang over a
 *      second line, which it does here.
 */
#pragma once

int probe(void);
""")
example(rejects = "file_header_tag_order", path = "include/@project_include_prefix@/probe.h",
        head = source_file("include/@project_include_prefix@/probe.h", "int settled(void);\n"),
        text = source_file("include/@project_include_prefix@/probe.h", "int settled(void);\n").replace(
            " *  @date January 1, 2026\n *  @brief One staged fixture for one rule.\n",
            " *  @brief One staged fixture for one rule.\n *  @date January 1, 2026\n"))

check("param_has_direction", paths = C_COMMENTED, view = "raw",
      patterns = {"param": "@param", "directed": r"@param\[(in|out|in,out)\]"}, unless = ["directed"],
      message = "{path} has a @param without an [in], [out] or [in,out] direction;\n" +
                "            write @param[in,out] for a mutated argument, never @param[inout]:")
example(accepts = "param_has_direction", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""int probe(void);
"""))
example(rejects = "param_has_direction", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Probes a value.
 *  @param value The value.
 */
int probe(int value);
"""))
example(rejects = "param_has_direction", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Probes a value.
 *  @param[inout] value The value.
 */
int probe(int *value);
"""))
example(accepts = "param_has_direction", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Probes a value.
 *  @param[in] value The value.
 *  @param[in,out] state The state.
 */
int probe(int value, int *state);
"""))
PARAM_SEED = """/**
 *  @brief Adds two values.
 *  @param[in] a The first value.
 */
int probe(int a, int b);
"""
example(rejects = "param_has_direction", path = "include/@project_include_prefix@/probe.h",
        head = source_file("include/@project_include_prefix@/probe.h", PARAM_SEED),
        text = source_file("include/@project_include_prefix@/probe.h", PARAM_SEED.replace("a The first value.\n", "a The first value.\n *  @param b The input.\n")))

C_KEYWORD_SPELLING = r"^__(restrict|inline|volatile|asm|attribute|builtin[A-Za-z0-9_]*|STDC)__$"

def _markdown_emphasis_absent_in_comments(c):
    lines = c.lines()
    emphasis = []
    for number in added_hit_lines(c, ["emphasis"]):
        if not c.has("documentation", number):
            continue
        text = re.sub(r"\*/\s*$", "", re.sub(r"^\s*(/\*\*|\*|//)", "", lines[number - 1], 1), 1)
        for match in re.finditer(MARKDOWN_EMPHASIS, text):
            word = match.group(0)
            if re.search(C_KEYWORD_SPELLING, word) or re.search(r"^__[a-z][a-z0-9_]*__$|^__[A-Z][A-Z0-9_]*__$", word):
                continue
            emphasis.append(word)
    if not emphasis:
        return []
    return [c.deny(emphasis, "%s uses Markdown emphasis in a comment, which Doxygen prints literally;\n" % c.path() +
                             "            use @b for a 1-2 token emphasis, plain prose otherwise:")]

MARKDOWN_EMPHASIS = r"\*\*[^*]+\*\*|__[A-Za-z0-9]([A-Za-z0-9 ,.-]*[A-Za-z0-9.])?__"

check("markdown_emphasis_absent_in_comments", _markdown_emphasis_absent_in_comments, paths = C_COMMENTED, view = "raw",
      patterns = {"documentation": DOCUMENTATION_LINE, "emphasis": MARKDOWN_EMPHASIS})
example(rejects = "markdown_emphasis_absent_in_comments", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Reads the **whole** buffer. */
int probe(void);
"""))
example(accepts = "markdown_emphasis_absent_in_comments", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Reads through a __restrict__ pointer and a __half2float(__x) call. */
int probe(void);
"""))

check("doxygen_command_not_glued", paths = C_COMMENTED, view = "raw",
      patterns = {"documentation": DOCUMENTATION_LINE,
                  "glued": r"[^\s]@(brief|section|subsection|param|tparam|returns?|ref|sa|see|note|file|date|author|c|p|b)\b"},
      message = "{path} glues a Doxygen command to the previous character;\n" +
                "            write `as @c foo does`, never `(@c foo)`:")
example(rejects = "doxygen_command_not_glued", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Reads the value (@p value) once. */
int probe(int value);
"""))
example(accepts = "doxygen_command_not_glued", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Reads @p value once, as ash@example.invalid would. */
int probe(int value);
"""))

check("doxygen_columns_unaligned", paths = C_COMMENTED, view = "raw",
      patterns = {"documentation": DOCUMENTATION_LINE,
                  "aligned": r"@(brief|param|tparam|returns?|retval|note|warning|details|pre|post|sa|see|ref|c|p|b)(\[[a-z,]+\])?  +[^\s]|" +
                             r"@(t?param(\[[a-z,]+\])?|retval) +[A-Za-z_][A-Za-z0-9_.]*  +[^\s]"},
      message = "{path} aligns Doxygen text into columns by hand;\n" +
                "            put one space after a command and after the name it documents:")
example(rejects = "doxygen_columns_unaligned", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief  Reads the value once.
 *
 *  Never twice, as the value is volatile.
 */
int probe(void);
"""))
example(rejects = "doxygen_columns_unaligned", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Probes two values.
 *  @param[in] a     The first value.
 *  @param[in] count The second value.
 */
int probe(int a, int count);
"""))
example(accepts = "doxygen_columns_unaligned", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Probes two values.
 *  @param[in] a The first value.
 *  @param[in] count The second value.
 */
int probe(int a, int count);
"""))

check("sa_names_identifiers_see_names_urls", paths = C_COMMENTED, view = "raw",
      patterns = {"mixed": r"@sa\s.*https?://|@see\s", "titled": r"@see\s.*https?://"}, unless = ["titled"],
      message = "{path} mixes the cross-reference tags; @sa names an identifier, @see names a URL:")
example(rejects = "sa_names_identifiers_see_names_urls", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Probes a value.
 *  @see probe_serial
 */
int probe(void);
"""))

check("cross_references_start_their_line", paths = C_COMMENTED, view = "raw",
      patterns = {"inline": r"^\s*(\*|/\*\*)\s.*[^\s*/]\s+@(sa|see)\s"},
      message = "{path} writes @sa or @see mid-line; start its own line, or name the symbol inline with @ref:")
example(rejects = "cross_references_start_their_line", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Agrees to polynomial precision, as in @sa probe_serial. */
int probe(void);
"""))
example(accepts = "cross_references_start_their_line", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Probes a value.
 *  @sa probe_serial
 *  @see Probe reference: https://example.invalid/probe
 */
int probe(void);
"""))

check("section_has_snake_case_identifier", paths = C_COMMENTED, view = "raw",
      patterns = {"section": r"@(section|subsection|subsubsection|page)\s",
                  "anchored": r"@(section|subsection|subsubsection|page)\s+[a-z][a-z0-9]*(_[a-z0-9]+)+\s+[^\s]"},
      unless = ["anchored"],
      message = "{path} adds a Doxygen section without a domain_topic anchor and a title;\n" +
                "            write @section dots_packing Packing Format, naming the file's domain first:")
example(rejects = "section_has_snake_case_identifier", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @section Finalize Output Types
 *
 *  Body.
 */
int probe(void);
"""))
example(rejects = "section_has_snake_case_identifier", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @section references References
 *
 *  Body.
 */
int probe(void);
"""))
example(accepts = "section_has_snake_case_identifier", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @section probe_finalize Finalize Output Types
 *
 *  Body.
 */
int probe(void);
"""))

SECTION_ANCHOR = r"@(section|subsection|subsubsection|page)\s+"

def _section_anchor_counts(t):
    """How many times the staged C sources define each Doxygen section anchor."""
    counts = {}
    for found in t.grep("index", SECTION_ANCHOR + "[a-z]", C_SOURCES):
        for match in re.finditer(SECTION_ANCHOR + r"([a-z][a-z0-9_]*)(\s|$)", found[2]):
            counts[match.group(2)] = counts.get(match.group(2), 0) + 1
    return counts

fact("section_anchor_counts", _section_anchor_counts)

def _section_anchor_unique(c):
    counts = c.fact("section_anchor_counts")
    duplicated = []
    for hit in c.hits("anchor"):
        anchor = re.match("[a-z0-9_]*", hit.text[hit.end - 1:]).group(0)
        if counts.get(anchor, 0) > 1:
            duplicated.append(anchor)
    if not duplicated:
        return []
    return [c.deny(duplicated, "%s reuses a Doxygen section anchor another file already defines; prefix it with this file's\n" % c.path() +
                               "            domain, as in dots_haswell_instructions:")]

check("section_anchor_unique", _section_anchor_unique, paths = C_COMMENTED, view = "raw",
      patterns = {"anchor": SECTION_ANCHOR + r"[a-z]"})
example(rejects = "section_anchor_unique", path = "include/@project_include_prefix@/first.h",
        text = source_file("include/@project_include_prefix@/first.h", "/**\n *  @section probe_shared Shared Topic\n *\n *  Body.\n */\nint first(void);\n"),
        files = {"include/@project_include_prefix@/second.h":
                 source_file("include/@project_include_prefix@/second.h", "/**\n *  @section probe_shared Shared Topic\n *\n *  Body.\n */\nint second(void);\n")})

check("member_docs_not_trailing", paths = C_COMMENTED, view = "raw",
      patterns = {"trailing": r"(//[/!]?<|///|/\*[*!]?<)", "leading": r"^\s*(\*(\s|$)|/\*|//)"}, unless = ["leading"],
      message = "{path} documents a member with a trailing marker;\n" +
                "            put a /** ... */ above the member, or fold the explanation into the type's docblock:")
example(rejects = "member_docs_not_trailing", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""struct probe_t {
    int value; /// The value.
};
"""))
example(accepts = "member_docs_not_trailing", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""struct probe_t {

    /** The value, never a trailing ///< column. */
    int value;
};
"""))
example(rejects = "member_docs_not_trailing", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""extern int probe_value; //< The value.
"""))

def _member_comments_above(c):
    if not c.hits("trailing"):
        return []
    lines = c.lines()
    trailing = []
    end = 0
    for opener in c.hit_lines("record"):
        if opener <= end:
            continue
        depth = 1
        end = len(lines)
        for number in range(opener + 1, len(lines) + 1):
            line = lines[number - 1]
            code = re.sub(r"\"([^\"\\]|\\.)*\"", "\"\"", line)
            depth += code.count("{") - code.count("}")
            if depth <= 0:
                end = number
                break
            if re.search(r"\\\s*$", code) or re.search(r"^\s*(//|/\*|\*|#|using\s)", code):
                continue
            if (c.is_added(number) and not re.search(r"(vendor|device)-boundary", line) and
                re.search(r"[\]A-Za-z0-9_);,]\s*(//[^/!]|/\*[^*])", code)):
                trailing.append(number)
    if not trailing:
        return []
    return [c.deny(trailing, "%s comments a field or enumerator on its own line's tail, which hover never shows;\n" % c.path() +
                             "            put a /** ... */ above it, or fold the explanation into the type's docblock:")]

check("member_comments_above", _member_comments_above, paths = C_COMMENTED, view = "raw",
      patterns = {"record": r"^\s*(typedef\s+)?(struct|union|enum)(\s+[A-Za-z_][A-Za-z0-9_:]*)?(\s*:[^{;(]*)?\s*\{\s*$",
                  "trailing": r"//[^/!]|/\*[^*]"})
example(rejects = "member_comments_above", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""typedef struct {
    int value; // The value.
} probe_t;
"""))
example(rejects = "member_comments_above", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""enum {
    probe_one_k = 1, /* One. */
};
"""))
example(accepts = "member_comments_above", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""static int probe(int value) {
    return value + 1; // Rounds up.
}
"""))

check("shape_spelled_bold_bracketed", paths = C_COMMENTED, view = "raw",
      patterns = {"documentation": DOCUMENTATION_LINE,
                  "shape": r"\[[A-Za-z_|]+ (x|×) [A-Za-z_|]+( (x|×) [A-Za-z_|]+)*\]|\[[A-Za-z_|]+×[A-Za-z_|]+(×[A-Za-z_|]+)*\]|" +
                           r"`[A-Za-z_]+ ?× ?[A-Za-z_]+( ?× ?[A-Za-z_]+)*`"},
      message = "{path} spells a shape with x or ×; write @b [rows,columns]:")
example(rejects = "shape_spelled_bold_bracketed", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Returns a matrix of shape [rows x columns]. */
int probe(void);
"""))
example(accepts = "shape_spelled_bold_bracketed", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Returns a matrix of shape @b [rows,columns], packed as 8 × 16-bit lanes, read at [max_lane]. */
int probe(void);
"""))
example(accepts = "shape_spelled_bold_bracketed", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""static inline void probe(int *max_value_output, int *max_index_output, int const *lanes, int max_lane) {
    *max_value_output = lanes[max_lane],
    *max_index_output = lanes[max_lane * 16];
}
"""))

check("tuple_spelled_bold_parenthesized", paths = C_COMMENTED, view = "raw",
      patterns = {"documentation": DOCUMENTATION_LINE,
                  "tuple": r"(`|@c\s+)\([A-Za-z_][A-Za-z0-9_]*(, ?[A-Za-z_][A-Za-z0-9_]*)+\)|`\([a-z_][a-z0-9_]*\)`|@c\s+\([a-z_][a-z0-9_]*\)|" +
                           r"@b\s+\([A-Za-z_][A-Za-z0-9_]*, "},
      message = "{path} spells a tuple of names apart from a shape; write @b (start,stop,limit) with no spaces:")
example(rejects = "tuple_spelled_bold_parenthesized", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Probes a value. */
static inline int probe(void) {
    // Reads the `(start, stop, limit)` a windowed call takes.
    return 0;
}
"""))
example(rejects = "tuple_spelled_bold_parenthesized", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Reads the @b (start, stop, limit) a windowed call takes. */
int probe(void);
"""))
example(rejects = "tuple_spelled_bold_parenthesized", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Probes a value. */
static inline int probe(void) {
    // Edge queries take two names, and medium queries `(target)` alone.
    return 0;
}
"""))
example(accepts = "tuple_spelled_bold_parenthesized", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Reads the @b (start,stop,limit) a windowed call takes, avoiding @b (CAS) loops, and calls
 *  <tt>hints(address, level)</tt> once per window. */
int probe(void);
"""))

check("call_not_marked", paths = C_COMMENTED, view = "raw",
      patterns = {"documentation": DOCUMENTATION_LINE, "call": r"@[cp]\s+[A-Za-z_][A-Za-z0-9_:.]*\([^)`\s]*\s"},
      message = "{path} marks a call with arguments, but the command binds one token; write <tt>insert(first, last)</tt>:")
example(rejects = "call_not_marked", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Balances the range from @c insert(first, last) in linear time. */
int probe(void);
"""))
example(accepts = "call_not_marked", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Balances the range from <tt>insert(first, last)</tt> in linear time, like @c reserve(). */
int probe(void);
"""))

MATH_OPERATOR = "(×|·|÷|≤|≥|≠|≈)"
CODE_EDGES = {"code": "@(code|verbatim)", "end": "@end(code|verbatim)"}

def _math_operators_spaced(c):
    if not c.hits("operator"):
        return []
    glued = []

    def check_glued(prose, number, line):
        prose = re.sub(r"'[^'\s]{1,4}'", "Q", prose)
        if (re.search(r"[^\s0-9(]" + MATH_OPERATOR, prose) or re.search(r"[0-9]" + MATH_OPERATOR + r"[^\s0-9,.;:)]", prose) or
            re.search(r"[\s(](×|·|÷|≠)[^\s]", prose) or re.search(r"[\s(](≤|≥|≈)[^\s0-9]", prose)):
            glued.append("line %d: %s" % (number, line))

    lines = c.lines()
    inside = False
    in_code = False
    for number in c.hit_lines(["comment", "code", "end", "close", "operator"]):
        line = lines[number - 1]
        if c.has("comment", number):
            inside = True
        if inside and c.has("code", number):
            in_code = True
        if c.has("operator", number) and c.is_added(number):
            line_comment = re.match(r"\s*//", line) != None
            if not inside and not line_comment and " // " in line:
                split = first_index(line, " // ")
                if line[:split].count("\"") % 2 == 0:
                    check_glued(re.sub("`[^`]*`", "C", line[split + 3:]), number, line)
            if (inside and not in_code) or line_comment:
                check_glued(re.sub(r"@b\s+[^\s]+", "B", without_code_spans(line)), number, line)
        if inside and c.has("end", number):
            in_code = False
        if c.has("close", number):
            inside = False
            in_code = False
    if not glued:
        return []
    return [c.deny(glued, "%s glues a math operator to its operands; space it, as in P × V or Δ × weight(right):" % c.path())]

check("math_operators_spaced", _math_operators_spaced, paths = C_COMMENTED, view = "raw",
      patterns = dict(CODE_EDGES, comment = r"^\s*/\*", close = r"\*/", operator = MATH_OPERATOR))
example(rejects = "math_operators_spaced", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** True if balanced: weight(left) ≤ Δ×weight(right). */
int probe(void);
"""))
example(accepts = "math_operators_spaced", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** True if weight(left) ≤ Δ × weight(right) on a 16×16 tile, 4× faster over @b [rows,2×ffn].
 *  The P × V and Q × Kᵀ products cost O(n · d) each, ≈128× less than before, skipping '×'. */
int probe(void);
"""))
example(rejects = "math_operators_spaced", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Scores accumulate P×V after the softmax. */
int probe(void);
"""))
example(rejects = "math_operators_spaced", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""int probe(int value) {
    return value * 2; // doubles the P×V tile
}
"""))

check("par_absent", paths = C_COMMENTED, view = "raw",
      patterns = {"documentation": DOCUMENTATION_LINE, "par": r"@par(\s|$)", "statuses": r"@par Statuses:\s*$"}, unless = ["statuses"],
      message = "{path} titles a paragraph with @par; write @pre for a precondition, prose for the rest,\n" +
                "            and keep @par for a `@par Statuses:` list:")
example(rejects = "par_absent", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Rebalances one node.
 *
 *  @par Complexity O(log n).
 */
int probe(void);
"""))
example(accepts = "par_absent", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Probes a value.
 *
 *  @par Statuses:
 *  - @c probe_success_k
 *  - @c probe_missing_k No capability has it.
 */
probe_status_t probe(void);
"""))

def _code_sample_comments_aligned(c):
    lines = c.lines()
    ragged_lines = []
    state = {"run": 0, "ragged": False, "touched": False, "first": 0, "expected": 0}

    def report():
        if state["run"] > 1 and state["ragged"] and state["touched"]:
            ragged_lines.append("line %d: trailing comments start at different columns" % state["first"])
        state["run"] = 0
        state["ragged"] = False
        state["touched"] = False

    in_code = False
    previous = 0
    for number in c.hit_lines(["code", "endcode", "sample"]):
        # Every line between two hits ends a run, as a line that is no commented sample line does.
        if number > previous + 1:
            report()
        previous = number
        if c.has("code", number):
            in_code = True
            report()
            continue
        if c.has("endcode", number):
            in_code = False
            report()
            continue
        if not in_code:
            report()
            continue
        column = first_index(lines[number - 1], " //")
        if not state["run"]:
            state["first"] = number
            state["expected"] = column
        elif column != state["expected"]:
            state["ragged"] = True
        state["run"] += 1
        if c.is_added(number):
            state["touched"] = True
    if previous < len(lines):
        report()
    if not ragged_lines:
        return []
    return [c.deny(ragged_lines, "%s lets the trailing comments of a @code sample drift; start them in one column:" % c.path())]

check("code_sample_comments_aligned", _code_sample_comments_aligned, paths = C_COMMENTED, view = "raw",
      patterns = {"code": "@code", "endcode": "@endcode", "sample": r"^\s*\*\s+[^\s/].* //"})
example(rejects = "code_sample_comments_aligned", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Lays out one table.
 *
 *  @code{.cpp}
 *  key_t *keys = (key_t *)memory;                  // Direct indexing
 *  mapped_t *values = (mapped_t *)(memory + bytes);   // Direct indexing
 *  @endcode
 */
int probe(void);
"""))
example(accepts = "code_sample_comments_aligned", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Lays out one table.
 *
 *  @code{.cpp}
 *  key_t *keys = (key_t *)memory;                    // Direct indexing
 *  mapped_t *values = (mapped_t *)(memory + bytes);  // Direct indexing
 *  @endcode
 */
int probe(void);
"""))
example(accepts = "code_sample_comments_aligned", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Accumulates [c_real × b_real, c_imag × b_imag, ...] with the sign flip deferred. */
int probe(void);
"""))

check("formula_not_in_backticks", paths = C_COMMENTED, view = "raw",
      patterns = {"documentation": DOCUMENTATION_LINE,
                  "formula": "`[^`]*(√|Σ|·|×|²|⟨|‖|ᵢ|ⱼ|ₖ|ᵀ|[^\\s^]\\^([0-9(]|T[^A-Za-z0-9_])|sqrt\\(|\\|\\|[^|`]+\\|\\|)[^`]*`|" +
                             "`\\[[^\\]`]*\\*[^\\]`]*\\]`|[@\\\\]f[$\\[]|\\$[A-Za-z(][^$`<]*\\$"},
      message = "{path} puts a formula in backticks or MathJax; write it as plain Unicode prose, as in aᵀ × M × b,\n" +
                "            or as a @verbatim block when it needs more than one line:")
example(rejects = "formula_not_in_backticks", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Probes a value. */
static inline int probe(void) {
    // Computes `1/√x` quickly.
    return 0;
}
"""))
example(rejects = "formula_not_in_backticks", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Accumulates $A*B$ over the whole stream. */
int probe(void);
"""))
example(accepts = "formula_not_in_backticks", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Computes 1/√x quickly, as Σᵢ xᵢ² over @c values. */
int probe(void);
"""))
example(rejects = "formula_not_in_backticks", path = "include/probe.h", text = source_file("include/probe.h", r"""/** Probes a value. */
static inline int probe(int value) {
    // Returns `a^T * M * b` for the metric tensor.
    return value;
}
"""))
example(rejects = "formula_not_in_backticks", path = "include/probe.h", text = source_file("include/probe.h", r"""/** Probes a value. */
static inline int probe(int value) {
    // Writes rows of shape `[tokens, heads * depth]`.
    return value;
}
"""))
example(accepts = "formula_not_in_backticks", path = "include/probe.h", text = source_file("include/probe.h", r"""/** Probes a value. */
static inline int probe(int value) {
    // Returns aᵀ × M × b, computed as `a * b + c` once `d >= rank`.
    return value;
}
"""))

check("formula_terms_unmarked", paths = C_COMMENTED, view = "raw",
      patterns = {"docblock": DOCBLOCK_LINE, "terms": r"@c\s+[^\s]+\s+(=|\+|-|\*|<|>|≤|≥|×|·)\s*[^\s]*\s*@c\s"},
      message = "{path} marks the terms of an equation one by one; write it as plain Unicode prose,\n" +
                "            as in size = 1 + size(left) + size(right):")
example(rejects = "formula_terms_unmarked", path = "include/probe.h", text = source_file("include/probe.h", r"""/** Counts the subtree, whose weight is @c size = 1 + @c size(left) + @c size(right). */
int probe(int value);
"""))
example(accepts = "formula_terms_unmarked", path = "include/probe.h", text = source_file("include/probe.h", r"""/** Counts the subtree, whose weight is size = 1 + size(left) + size(right), as @c probe reports. */
int probe(int value);
"""))
example(accepts = "formula_terms_unmarked", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""template <typename indexes_type_>
std::size_t probe(u64_t seed) {
    using key_t = typename indexes_type_::key_t;
    constexpr std::size_t samples_k = 32;
    constexpr std::size_t wanted_k = 10;
    return samples_k + wanted_k + seed;
}
"""))

def _docblock_preceded_by_blank_line(c):
    cramped = ["line %d: no empty line above the docblock" % hit.line for hit in c.hits("open")
               if hit.line >= 2 and not c.has("copydoc", hit.line) and not c.has("blank", hit.line - 1) and
                  not c.has("access", hit.line - 1)]
    if not cramped:
        return []
    return [c.deny(cramped, "%s opens a docblock against the line above; every /** takes an empty line above it,\n" % c.path() +
                            "            an opening brace included:")]

check("docblock_preceded_by_blank_line", _docblock_preceded_by_blank_line, paths = C_COMMENTED, view = "raw",
      patterns = {"open": r"^\s*/\*\*", "copydoc": r"^\s*/\*\* @copydoc [^\s]+ \*/\s*$", "blank": r"^\s*$",
                  "access": r"^\s*(public|private|protected):\s*$"})
example(rejects = "docblock_preceded_by_blank_line", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""int first(void);
/** Second. */
int second(void);
"""))
example(accepts = "docblock_preceded_by_blank_line", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** First. */
int first(void);
/** @copydoc first */
int second(void);
/** @copydoc first */
int third(void);
"""))

EMPTY_COMMENT_LINE = r"^\s*\*\s*$"

def _brief_absent_on_lone_paragraph(c):
    last = len(c.lines())
    lone = []
    for opener, closer in _docblocks(c):
        span = range(opener, min(closer, last) + 1)
        if (any([c.is_added(line) for line in span]) and any([c.has("brief", line) for line in span]) and
            not any([c.has("section", line) or c.has("blank", line) for line in span])):
            lone.append("line %d: @brief with nothing to separate it from" % opener)
    if not lone:
        return []
    return [c.deny(lone, "%s tags a one-paragraph docblock with @brief; drop the tag, it earns its place\n" % c.path() +
                         "            only above a body paragraph or a tag section:")]

check("brief_absent_on_lone_paragraph", _brief_absent_on_lone_paragraph, paths = C_COMMENTED, view = "raw", when = "always",
      patterns = dict(DOCBLOCK_EDGES, brief = "@brief", blank = EMPTY_COMMENT_LINE,
                      section = r"^\s*(/\*\*|\*)\s*@(param|tparam|return|returns|retval|par|sa|see|note|warning|throws|pre|post|file|" +
                                r"author|date|section|code)([^a-z]|$)"))
example(rejects = "brief_absent_on_lone_paragraph", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** @brief Lonely. */
int probe(void);
"""))

def _brief_required_before_section(c):
    lines = c.lines()
    missing = []
    for opener, closer in _docblocks(c):
        span = range(opener, min(closer, len(lines)) + 1)
        if not any([c.is_added(line) for line in span]) or any([c.has("brief", line) or c.has("file", line) for line in span]):
            continue
        blank = False
        first = ""
        for line in span:
            if line > opener and c.has("blank", line) and first != "":
                blank = True
            if first == "":
                first = re.sub(r"\s*\*/.*$", "", re.sub(r"^\s*(/\*\*|\*)\s*", "", lines[line - 1], 1), 1)
        if first != "" and not first.startswith("@") and (blank or any([c.has("section", line) for line in span])):
            missing.append("line %d: a summary and a section, but no @brief" % opener)
    if not missing:
        return []
    return [c.deny(missing, "%s has a docblock whose summary sits above a section with no @brief;\n" % c.path() +
                            "            the tag is what separates the two:")]

check("brief_required_before_section", _brief_required_before_section, paths = C_COMMENTED, view = "raw", when = "always",
      patterns = dict(DOCBLOCK_EDGES, brief = "@brief", file = "@file", blank = EMPTY_COMMENT_LINE,
                      section = r"^\s*(/\*\*|\*)\s*@(param|tparam|return|returns|retval|par|sa|see|note|warning|throws|pre|post)([^a-z]|$)"))
example(rejects = "brief_required_before_section", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  Summary without the tag.
 *
 *  @param[in] value The value.
 */
int probe(int value);
"""))

TAG_ENTRY = r"^\s*(/\*\*|\*)\s*@(brief|param|tparam|return|returns|retval|note|warning|sa|see|throws|pre|post)([^a-z]|$)"

def _tag_entries_span_at_most_three_lines(c):
    last = len(c.lines())
    sprawling = []
    for hit in c.hits("tag"):
        if c.has("close", hit.line):
            continue
        span = 1
        for continued in range(hit.line + 1, last + 1):
            if c.has("blank", continued) or c.has("close", continued) or c.has("tagged", continued):
                break
            span += 1
        if span > 3:
            tag = re.sub(r"[^a-z].*$", "", re.sub(r"^[^@]*@", "", hit.text, 1), 1)
            sprawling.append("line %d: @%s runs %d lines" % (hit.line, tag, span))
    if not sprawling:
        return []
    return [c.deny(sprawling, "%s lets a tag entry run past three lines; keep it short and move the rest into an\n" % c.path() +
                              "            unindented body paragraph below the tags:")]

check("tag_entries_span_at_most_three_lines", _tag_entries_span_at_most_three_lines, paths = C_COMMENTED, view = "raw",
      patterns = {"tag": TAG_ENTRY, "close": r"\*/", "blank": EMPTY_COMMENT_LINE, "tagged": r"^\s*\*\s*@"})
example(rejects = "tag_entries_span_at_most_three_lines", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Probes a value whose summary is long enough to wrap, spelling out every constraint it
 *      keeps across the call, and then some more, so that it has to hang over a second line, and
 *      then a third line, and then yet another line past the limit of three lines, which is one too
 *      many for any summary that wants to stay a summary.
 *  @param[in] value The value.
 */
int probe(int value);
"""))
example(accepts = "tag_entries_span_at_most_three_lines", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Probes the rows.
 *  @param[in] rows_count How many rows @p values holds.
 *  @param[in] values Values of shape @b [rows_count,depth_count].
 *  @param[in] depth_count How many values each row holds.
 */
int probe(int rows_count, float const *values, int depth_count);
"""))
example(rejects = "tag_entries_span_at_most_three_lines", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Do several threads see one address space, so atomics and parks mean anything?
 *  @note Always true where a kernel schedules the threads. On WebAssembly it is a build-time
 *      choice: @c -pthread puts each worker on its own Web Worker over a shared memory. Without it
 *      a module has one thread, and @c std::atomic degenerates to plain loads as no other thread
 *      can contend for the same address.
 */
int probe(void);
"""))

LIST_ITEM = r"^\s*\*\s+(-|[0-9]+\.) "

def _tag_continuation_hanging_indent(c):
    lines = c.lines()
    ragged = []
    inside = False
    in_code = False
    anchor = 0
    # Only the lines these keys hit move the state; every other line can only be a continuation to measure.
    for number in _hit_or_added_lines(c, ["open", "code", "end", "close", "tag", "item", "reset"], len(lines)):
        text = lines[number - 1]
        if c.has("open", number):
            inside = True
            anchor = 0
            in_code = False
        if not inside:
            continue
        if c.has("code", number):
            in_code = True
            anchor = 0
        if c.has("end", number):
            in_code = False
            continue
        if c.has("close", number):
            inside = False
            anchor = 0
        if in_code:
            continue
        if c.has("tag", number):
            anchor = first_index(text, "@") + 4
            continue
        if c.has("item", number):
            anchor = _match_length(r"\s*\*\s+(-|[0-9]+\.)\s+", text) + 1
            continue
        if c.has("reset", number):
            anchor = 0
            continue
        if anchor and c.is_added(number):
            column = _match_length(r"\s*\*\s*", text) + 1
            if column != anchor:
                ragged.append("line %d: continuation starts at column %d, expected %d" % (number, column, anchor))
    if not ragged:
        return []
    return [c.deny(ragged, "%s misaligns a continuation line; a tag continuation hangs 4 columns past its @,\n" % c.path() +
                           "            a bullet or numbered-item continuation aligns under the item text:")]

check("tag_continuation_hanging_indent", _tag_continuation_hanging_indent, paths = C_COMMENTED, view = "raw", when = "always",
      patterns = dict(DOCBLOCK_EDGES, tag = TAG_ENTRY, item = LIST_ITEM, reset = r"^\s*\*(\s*$|\s*@|/)", **CODE_EDGES))
example(rejects = "tag_continuation_hanging_indent", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Probes a value whose summary is long enough to wrap, spelling out every constraint it
 *         keeps across the call.
 *  @param[in] value The value.
 */
int probe(int value);
"""))
example(rejects = "tag_continuation_hanging_indent", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Probes a value.
 *
 *  - @c first_k, whose description is long enough to wrap, spelling out every constraint that it
 *      keeps across the call.
 */
int probe(void);
"""))

def _bullet_spans_at_most_three_lines(c):
    lines = c.lines()
    sprawling = []
    item = {"start": 0, "lines": 0, "touched": False}

    def report():
        if item["start"] and item["lines"] > 3 and item["touched"]:
            sprawling.append("line %d: item runs %d lines" % (item["start"], item["lines"]))
        item["start"] = 0

    inside = False
    in_code = False
    previous = 0
    for number in c.hit_lines(["comment", "code", "end", "close", "item", "continued", "indented"]):
        # A line between two hits is prose of no item, which ends the open one inside a comment outside code.
        if number > previous + 1 and inside and not in_code:
            report()
        previous = number
        if c.has("comment", number):
            inside = True
            in_code = False
        if not inside:
            continue
        if c.has("code", number):
            in_code = True
        if c.has("end", number):
            in_code = False
            continue
        if c.has("close", number) and not c.has("item", number):
            report()
            inside = False
            continue
        if in_code:
            continue
        if c.has("item", number):
            report()
            item["start"] = number
            item["lines"] = 1
            item["touched"] = c.is_added(number)
            if c.has("close", number):
                report()
                inside = False
            continue
        if item["start"] and c.has("continued", number) and not c.has("indented", number):
            item["lines"] += 1
            if c.is_added(number):
                item["touched"] = True
            continue
        report()
    if previous < len(lines) and inside and not in_code:
        report()
    if not sprawling:
        return []
    return [c.deny(sprawling, "%s writes a list item past three lines; turn it into a paragraph that opens with the\n" % c.path() +
                              "            item's name, and keep bullets for short entries:")]

check("bullet_spans_at_most_three_lines", _bullet_spans_at_most_three_lines, paths = C_COMMENTED, view = "raw",
      patterns = dict(CODE_EDGES, comment = r"^\s*/\*", close = r"\*/", item = LIST_ITEM, continued = r"^\s*\*\s+[^\s@]",
                      indented = r"^\s*\*  [^ ]"))
example(rejects = "bullet_spans_at_most_three_lines", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Lists the rejected experiments.
 *
 *  - @c rcpps_k with Newton-Raphson refinement: fast reciprocal approximation, ~4 cycles, with one
 *    refinement iteration for ~22-bit precision, tested as an alternative to VDIVPS, ~11 cycles.
 *    Did not improve performance combined with Estrin's scheme, likely because the division is not
 *    on the critical path when processing large arrays of inputs.
 */
int probe(void);
"""))
example(accepts = "bullet_spans_at_most_three_lines", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Probes a value whose summary is long enough to wrap, spelling out every constraint it
 *      keeps across the call.
 *  @param[in] value The value, whose description is also long enough to wrap onto another line of
 *      its own, with room to spare.
 *
 *  - @c first_k, whose description is long enough to wrap, spelling out every constraint that it
 *    keeps across the call.
 *  - @c second_k, whose description is long enough to wrap, spelling out every constraint that it
 *    keeps across the call.
 */
int probe(int value);
"""))

def _docblock_brackets_match_content(c):
    lines = c.lines()
    shape = []

    def judge(opener, closer):
        span = range(opener, min(closer, len(lines)) + 1)
        if not any([c.is_added(line) for line in span]):
            return
        tagged = any([c.has("tagged", line) for line in span])
        bare_opener = re.search(r"^\s*/\*\*?\s*$", lines[opener - 1]) != None
        bare_closer = re.search(r"^\s*\*/\s*$", _line_at(lines, closer)) != None
        if bare_opener != bare_closer:
            shape.append("line %d: %s opener but %s closer" % (opener, "a bare" if bare_opener else "a text-carrying",
                                                                "a bare" if bare_closer else "a text-carrying"))
        elif is_docblock_opener(lines[opener - 1]) and tagged and not bare_opener:
            shape.append("line %d: tagged docblock without its own /** and */ lines" % opener)
        elif not tagged and bare_opener:
            shape.append("line %d: untagged comment spending lines on bare openers and closers" % opener)

    opener = 0
    for number in c.hit_lines(["comment", "close"]):
        if not opener:
            if c.has("comment", number) and not c.has("close", number):
                opener = number
            continue
        if c.has("close", number):
            judge(opener, number)
            opener = 0
    if opener:
        judge(opener, len(lines) + 1)
    if not shape:
        return []
    return [c.deny(shape, "%s mismatches a comment's brackets; an opener carrying text closes on the last text line,\n" % c.path() +
                          "            a bare opener takes a bare closer, and only a tagged docblock uses bare lines:")]

COMMENT_BRACKETS = {
    "comment": r"^\s*/\*",
    "close": r"\*/",
    "tagged": r"^\s*(/\*\*|\*)\s*@(brief|param|tparam|return|returns|retval|sa|see|note|warning|throws|pre|post|file|author|date|" +
              r"section|subsection|code|verbatim|par|details|deprecated|warning|li)([^a-z{]|\{|$)|" +
              r"^\s*\*\s+[A-Z][A-Za-z]*( [A-Za-z]+)?( [A-Za-z]+)?: |^\s*\*\s*(```|@example)",
}

check("docblock_brackets_match_content", _docblock_brackets_match_content, paths = C_COMMENTED, view = "raw", when = "always",
      patterns = COMMENT_BRACKETS)
example(rejects = "docblock_brackets_match_content", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Prose that runs long enough to wrap onto a second line, spelling out every constraint it keeps
 *  across the call.
 */
int probe(void);
"""))
example(rejects = "docblock_brackets_match_content", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** @brief Probes a value.
 *  @param[in] value The value. */
int probe(int value);
"""))
example(accepts = "docblock_brackets_match_content", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Prose that runs long enough to wrap onto a second line, spelling out every constraint it keeps
 *  across the call. */
int probe(void);
"""))
example(rejects = "docblock_brackets_match_content", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/*  Backends from Ampere on, with every call asynchronous on its stream and every pointer reachable
 *  from the device.
 */
int probe(void);
"""))
example(accepts = "docblock_brackets_match_content", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/*  Backends from Ampere on, with every call asynchronous on its stream and every pointer reachable
 *  from the device. */
int first(void);

/*  Backends from Ampere on, with every call asynchronous on its stream and every pointer reachable
 *  from the device.
 *
 *  A second paragraph closes on its last line. */
int second(void);
"""))
example(rejects = "docblock_brackets_match_content", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/*
 *  Layer 2 is capabilities, each answering exactly one question.
 */
int probe(void);
"""))
example(rejects = "docblock_brackets_match_content", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Tri-state glyphs:
 *  @verbatim
 *  ● compiled and usable
 *  ○ neither
 *  @endverbatim */
int probe(void);
"""))
example(rejects = "docblock_brackets_match_content", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Prints the site.
 *
 *  @code{.c}
 *  puts(site);
 *  @endcode */
int probe(void);

static char const *const site = "https://example.com/probe";
"""))

def _section_surrounded_by_blank_comment_lines(c):
    cramped = []
    for line in added_hit_lines(c, ["section"]):
        if c.has("blank", line - 1) and c.has("bare", line - 2):
            cramped.append("line %d: empty comment line between the opener and its @section" % line)
        elif not c.has("above", line - 1):
            cramped.append("line %d: no empty comment line above the @section" % line)
        if not c.has("blank", line + 1):
            cramped.append("line %d: no empty comment line below the @section" % line)
    if not cramped:
        return []
    return [c.deny(cramped, "%s crams an @section against its neighbors; keep one empty comment line\n" % c.path() +
                            "            above and below every @section heading:")]

check("section_surrounded_by_blank_comment_lines", _section_surrounded_by_blank_comment_lines, paths = C_COMMENTED, view = "raw",
      patterns = {"section": "@section", "blank": EMPTY_COMMENT_LINE, "bare": r"^\s*/\*\*\s*$", "above": r"^\s*(\*|/\*\*)\s*$"})
example(rejects = "section_surrounded_by_blank_comment_lines", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Probes a value first.
 *  @section probe_topic Topic
 *
 *  Body.
 */
int probe(void);
"""))

def _par_surrounded_by_blank_comment_lines(c):
    last = len(c.lines())
    cramped = []
    for hit in c.hits("par"):
        if not c.has("blank", hit.line - 1):
            cramped.append("line %d: no empty comment line above the @par" % hit.line)
        below = hit.line + 1
        for _ in range(last + 1):
            if not c.has("listed", below):
                break
            below += 1
        if not c.has("blank", below) and not c.has("closer", below):
            cramped.append("line %d: no empty comment line below the @par" % hit.line)
    if not cramped:
        return []
    return [c.deny(cramped, "%s crams a @par against its neighbors; keep one empty comment line\n" % c.path() +
                            "            above it, and below its list unless the docblock ends there:")]

check("par_surrounded_by_blank_comment_lines", _par_surrounded_by_blank_comment_lines, paths = C_COMMENTED, view = "raw",
      patterns = {"par": r"^\s*\*\s*@par(\s|$)", "blank": EMPTY_COMMENT_LINE, "listed": r"^\s*\*\s+-\s|^\s*\*\s\s\s+[^\s]",
                  "closer": r"^\s*\*/\s*$"})
example(rejects = "par_surrounded_by_blank_comment_lines", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Probes a value.
 *  @par Statuses:
 *  - @c probe_success_k
 */
probe_status_t probe(void);
"""))

def _approved_codegen_macros(t):
    """The `StatementMacros` entries of the staged .clang-format, else of the copy beside the hooks."""
    text = t.read("index", ".clang-format")
    if text == None:
        text = t.read("hooks", ".clang-format")
    approved = []
    listed = False
    for line in (text or "").split("\n"):
        if line.startswith("StatementMacros:"):
            listed = True
            continue
        if re.match("[^ ]", line):
            listed = False
        if listed:
            approved.extend(re.sub("^ *- *", "", line, 1).split())
    return approved

fact("approved_codegen_macros", _approved_codegen_macros)

def _codegen_macros_are_approved(c):
    prefix = c.setting("codegen_macro_prefix")
    if not prefix:
        return []
    unapproved = []
    for hit in c.hits("define"):
        definition = re.match(r"\s*#\s*define\s+" + prefix + r"[A-Za-z0-9_]+\(", hit.text)
        if definition == None:
            continue
        approved = c.fact("approved_codegen_macros")
        for match in re.finditer(prefix + "[A-Za-z0-9_]+", definition.group(0)):
            if not match.group(0) in approved:
                unapproved.append(match.group(0))
    if not unapproved:
        return []
    return [c.deny(unapproved, "%s defines a code-generation macro family nobody approved;\n" % c.path() +
                               "            a new one needs Ash's approval, so list it in .clang-format's StatementMacros in the same commit:")]

check("codegen_macros_are_approved", _codegen_macros_are_approved,
      paths = within(["c", "cpp", "include"], [glob[1:] for glob in C_SOURCES]), view = "raw",
      patterns = {"define": r"^\s*#\s*define\s"})

def _no_cast_indexing(c):
    chains = ["line %d: %s" % (number, line) for number, line in enumerate(c.lines(view = "code"), 1) if c.is_added(number) and
              re.search(r"\(\(\s*[A-Za-z_][A-Za-z0-9_ ]*\*+\s*\)[^()]*(\([^()]*\))?[^()]*\)\s*\[", line)]
    if not chains:
        return []
    return [c.deny(chains, "%s indexes through a cast;\n" % c.path() +
                           "            bind a typed pointer to a named local and index it:")]

check("no_cast_indexing", _no_cast_indexing, paths = C_SOURCES, view = "code", patterns = {"cast": r"\(\("})

def _function_pointers_skip_uintptr(c):
    lines = c.lines(view = "code")
    pointer_types = {}
    for line in lines:
        match = re.search(r"\(\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*\(", line)
        if match and re.search(r"(^|[^A-Za-z0-9_])typedef([^A-Za-z0-9_]|$)", line):
            pointer_types[match.group(1)] = True
    trips = []
    for number in c.hit_lines(["trip"]):
        if not c.is_added(number):
            continue
        line = lines[number - 1]
        slot = re.search(r"(^|[^A-Za-z0-9_])Py_[a-z]+_[a-z_]+\s*,", line) or re.search(r"PyType_GetSlot\s*\(", line)
        for match in re.finditer(r"\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\**\s*\)\s*\(\s*uintptr_t\s*\)", line):
            if slot or match.group(1) in pointer_types:
                trips.append("line %d: %s" % (number, line.strip()))
                break
    if not trips:
        return []
    return [c.deny(trips, "%s routes a function pointer through `uintptr_t`, which only hides the cast;\n" % c.path() +
                          "            cast directly, as CPython and NumPy do: `(void *)function` in a slot table, `(type)table[index]`:")]

check("function_pointers_skip_uintptr", _function_pointers_skip_uintptr, paths = C_SOURCES, view = "code",
      patterns = {"trip": r"\(\s*uintptr_t\s*\)"})
example(rejects = "function_pointers_skip_uintptr", path = "python/probe.c", text = source_file("python/probe.c", r"""static PyType_Slot probe_slots[] = {
    {Py_tp_init, (void *)(uintptr_t)probe_initialize},
    {0, NULL},
};
"""))
example(rejects = "function_pointers_skip_uintptr", path = "python/probe.c", text = source_file("python/probe.c", r"""typedef PyObject *(*probe_lookup_t)(int kind);
static PyObject *probe_find(void **table, int kind) { return ((probe_lookup_t)(uintptr_t)table[3])(kind); }
"""))
example(accepts = "function_pointers_skip_uintptr", path = "python/probe.c", text = source_file("python/probe.c", r"""static PyType_Slot probe_slots[] = {
    {Py_tp_init, (void *)probe_initialize},
    {0, NULL},
};
"""))
example(accepts = "function_pointers_skip_uintptr", path = "c/probe.c", text = source_file("c/probe.c", r"""static void *const probe_stand_ins[2] = {(void *)(uintptr_t)0x1000, (void *)(uintptr_t)0x2000};
static int probe_flagged(unsigned flags, void *closure) { return (flags & (unsigned)(uintptr_t)closure) != 0; }
"""))

TEX_COMMAND = (r"\\(cdot|times|frac|sum|prod|sqrt|log|ln|exp|text|mathrm|mathbf|left|right|leq?|geq?|neq?|approx|infty|" +
               r"varepsilon|epsilon|alpha|beta|gamma|delta|sigma|lambda|theta|top|circ|bar|hat|ldots|cdots|lfloor|rfloor|" +
               r"lceil|rceil)([^A-Za-z]|$)")

def _markdown_tex_not_in_code_spans(c):
    lines = c.lines()
    spans = []
    fenced = False
    for number in c.hit_lines(["fence", "span"]):
        if c.has("fence", number):
            fenced = not fenced
            continue
        if fenced or not c.is_added(number):
            continue
        for match in re.finditer("`[^`]+`", lines[number - 1]):
            span = match.group(0)
            if re.search(TEX_COMMAND, span) or re.search(r"(^|[^A-Za-z0-9_])[A-Za-z][_^]\{", span):
                spans.append("line %d: %s" % (number, span))
                break
    if not spans:
        return []
    return [c.deny(spans, "%s puts TeX inside a Markdown code span, which renders it literally; write it between $ signs:" % c.path())]

check("markdown_tex_not_in_code_spans", _markdown_tex_not_in_code_spans, paths = ["*.md"], view = "raw",
      patterns = {"fence": r"^\s*```", "span": "`[^`]+`"})
example(rejects = "markdown_tex_not_in_code_spans", path = "README.md", text = source_file("README.md", r"""Rows count `4 \cdot h \cdot n_q` operations.
"""))
example(rejects = "markdown_tex_not_in_code_spans", path = "README.md", text = source_file("README.md", r"""Each head reads `n_{kv}` keys.
"""))
example(accepts = "markdown_tex_not_in_code_spans", path = "README.md", text = source_file("README.md", r"""Rows count $4 \cdot h \cdot n_{kv}$ operations, and `printf("\n")`, `"\x41"` or `probe_{operation}_{type}` stay code.
"""))

def _markdown_code_spans_apart(c):
    rust = c.path().endswith(".rs")
    lines = c.lines()
    fenced = False
    adjacent = []
    previous = 0
    for number in c.hit_lines(["doc", "doc_fence", "span"] if rust else ["fence", "span"]):
        text = lines[number - 1]
        line = text
        if rust:
            # Rust reads only its doc comments, and any other line closes a fence.
            if number > previous + 1 or not c.has("doc", number):
                fenced = False
            previous = number
            if not c.has("doc", number):
                continue
            line = line[re.match(r"\s*//[/!]", line).end():]
        if c.has("doc_fence" if rust else "fence", number):
            fenced = not fenced
            continue
        if fenced or not c.is_added(number):
            continue
        spans = 0
        for _ in range(len(line)):
            span = re.search("`[^`]+`", line)
            if span == None:
                break
            if spans > 0 and re.fullmatch(r"\s+", line[:span.start()]):
                adjacent.append("line %d: %s" % (number, text))
                break
            spans += 1
            line = line[span.end():]
    if not adjacent:
        return []
    return [c.deny(adjacent, "%s puts two code spans side by side; name one in prose and keep one span:" % c.path())]

check("markdown_code_spans_apart", _markdown_code_spans_apart, paths = ["*.md", "*.rs"], view = "raw",
      patterns = {"fence": r"^\s*(```|~~~)", "doc": r"^\s*//[/!]", "doc_fence": r"^\s*//[/!]\s*(```|~~~)", "span": "`"})
example(rejects = "markdown_code_spans_apart", path = "README.md", text = source_file("README.md", r"""Scores land in a `[queries, candidates]` `TensorSpan` of the caller.
"""))
example(rejects = "markdown_code_spans_apart", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""/// Returns the `f32` `Vec` of scores.
pub fn probe() -> Vec<f32> {
    Vec::new()
}
"""))
example(accepts = "markdown_code_spans_apart", path = "README.md", text = source_file("README.md", r"""Scores land in a tensor span of `[queries, candidates]` shape, as `TensorSpan`, `f32` or `f64`.

```sh
echo `probe` `probe`
```
"""))
example(accepts = "markdown_code_spans_apart", path = "docs/guide.md", text = source_file("docs/guide.md", r"""* The binding reads <code>x <- y</code> and <code>a < b->c</code> as code.
"""))
example(accepts = "markdown_code_spans_apart", path = "python/probe.py", text = source_file("python/probe.py", r"""
def probe(marker: str = "#") -> int:
    return len(marker)
"""))

def _markdown_tables_stay_narrow(c):
    lines = c.lines()
    fenced = False
    wide = []
    for number in c.hit_lines(["fence", "row"]):
        if c.has("fence", number):
            fenced = not fenced
            continue
        line = lines[number - 1]
        if fenced or not c.is_added(number) or re.fullmatch(r"\s*\|[\s:|-]*\|?\s*", line):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        # Link targets never render, and non-ASCII letters count as none, so both runners measure alike.
        shown = re.sub(r"[^\x00-\x7f]", "", re.sub(r"\]\[[^\]]*\]|\]\([^)]*\)", "]", " | ".join(cells)))
        if len(shown) > MARKDOWN_TABLE_WIDTH:
            wide.append("line %d: %d characters" % (number, len(shown)))
    if not wide:
        return []
    return [c.deny(wide, "%s writes a table row wider than %d characters, which scrolls sideways; keep each cell to a\n" % (c.path(), MARKDOWN_TABLE_WIDTH) +
                   "few words and move the explanations into a block quote of superscript notes under the table:")]

MARKDOWN_TABLE_WIDTH = 120

check("markdown_tables_stay_narrow", _markdown_tables_stay_narrow, paths = ["*.md"], view = "raw",
      patterns = {"fence": r"^\s*(```|~~~)", "row": r"^\s*\|"})
example(rejects = "markdown_tables_stay_narrow", path = "docs/guide.md", text = source_file("docs/guide.md", r"""| Feature   | Ours | Theirs |
| :-------- | :--- | :----- |
| Precision | Sub-byte to Float64 types, widened per scalar type, with compensated sums and exact results where it applies | Partial Float16 |
"""))
example(accepts = "markdown_tables_stay_narrow", path = "docs/guide.md", text = source_file("docs/guide.md", r"""| Feature   | Ours                  | Theirs            |
| :-------- | :-------------------- | :---------------- |
| Precision | Sub-byte to Float64 ¹ | Partial Float16 ² |

> ¹ Widened per scalar type, with compensated sums and exact results where it applies.
> ² No Float8 or sub-byte types.

```text
| A wide row in a fence | stays as written, because it shows output rather than a table to read, so no limit applies |
```
"""))

def _markdown_code_follows_prose(c):
    lines = c.lines()
    fenced = False
    before = "prose"
    found = []
    for index in range(len(lines)):
        line = lines[index]
        if re.match(r"(```|~~~)", line):
            if not fenced and c.is_added(index + 1):
                if before == "heading":
                    found.append("line %d: the code block opens its section" % (index + 1))
                elif before == "fence":
                    found.append("line %d: the code block follows another" % (index + 1))
            fenced = not fenced
            before = "fence"
            continue
        if fenced or not line.strip():
            continue
        before = "heading" if re.match(r"#{1,6} ", line) else "prose"
    if not found:
        return []
    return [c.deny(found, "%s starts a code block with no sentence before it, which renders as two blocks in a row on the\n" % c.path() +
                   "website; say what the snippet does first:")]

# A fence indented under a list item belongs to that item, so only fences at the margin are judged.
check("markdown_code_follows_prose", _markdown_code_follows_prose, paths = ["*.md"], view = "raw",
      patterns = {"fence": r"^(```|~~~)"})
example(rejects = "markdown_code_follows_prose", path = "docs/guide.md", text = source_file("docs/guide.md", r"""## Saving

```python
index.save("index.safegraphs")
```
"""))
example(rejects = "markdown_code_follows_prose", path = "README.md", text = source_file("README.md", r"""Build the library, then link it:

```sh
cmake --build build
```

```go
import "github.com/unum-cloud/usearch/golang"
```
"""))
example(accepts = "markdown_code_follows_prose", path = "docs/guide.md", text = source_file("docs/guide.md", r"""## Saving

Save the index to one file, then load it back:

```python
index.save("index.safegraphs")
```

- Install the wheel first:

  ```sh
  pip install usearch
  ```
"""))

# Superscript digits as UTF-8 alternatives, because every text is bytes and a class would match each byte alone.
SUPERSCRIPT = "(¹|²|³|⁴|⁵|⁶|⁷|⁸|⁹|⁰)"
MARKDOWN_NOTE = r"^\s*>\s*" + SUPERSCRIPT + r"+\s"

def _unfenced_added_lines(c, key):
    """The added lines where `key` hits outside fenced code, as the check's `fence` pattern opens and closes it."""
    fenced = False
    found = []
    for number in c.hit_lines(["fence", key]):
        if c.has("fence", number):
            fenced = not fenced
        elif not fenced and c.is_added(number):
            found.append(number)
    return found

def _markdown_superscripts_spaced(c):
    lines = c.lines()
    markers = {}
    fenced = False
    for number in c.hit_lines(["fence", "note"]):
        if c.has("fence", number):
            fenced = not fenced
        elif not fenced:
            markers[re.match(r"\s*>\s*(" + SUPERSCRIPT + "+)", lines[number - 1]).group(1)] = True
    glued = []
    for number in _unfenced_added_lines(c, "superscript"):
        text = without_code_spans(lines[number - 1])
        for run in re.finditer("(" + SUPERSCRIPT + ")+", text):
            # Only a note marker must stand apart, so math such as n² keeps its exponent attached.
            notes = run.group(0) in markers or not [digit for digit in re.findall(SUPERSCRIPT, run.group(0)) if digit not in markers]
            if run.start() > 0 and not text[run.start() - 1].isspace() and notes:
                glued.append(number)
                break
    if not glued:
        return []
    return [c.deny(glued, "%s glues a footnote superscript to the word before it; put a space between them, as in rows ¹:" % c.path())]

check("markdown_superscripts_spaced", _markdown_superscripts_spaced, paths = ["*.md"], view = "raw",
      patterns = {"fence": r"^\s*(```|~~~)", "note": MARKDOWN_NOTE, "superscript": SUPERSCRIPT})
example(rejects = "markdown_superscripts_spaced", path = "docs/guide.md", text = source_file("docs/guide.md", r"""| Index | Mode   |
| :---- | :----- |
| Dense | rows¹  |

> ¹ Shapes open read-only.
"""))
example(accepts = "markdown_superscripts_spaced", path = "docs/guide.md", text = source_file("docs/guide.md", r"""| Index | Mode   |
| :---- | :----- |
| Dense | rows ¹ |

> ¹ Shapes open read-only.

Costs grow as n² or O(n²) in [MCR²], and `rows¹` stays code.
"""))

def _markdown_footnotes_quoted(c):
    loose = _unfenced_added_lines(c, "opener")
    if not loose:
        return []
    return [c.deny(loose, "%s opens a line with a footnote superscript outside a block quote; quote the notes under the table,\n" % c.path() +
                   "as in > ¹ Shapes open read-only.:")]

check("markdown_footnotes_quoted", _markdown_footnotes_quoted, paths = ["*.md"], view = "raw",
      patterns = {"fence": r"^\s*(```|~~~)", "opener": r"^\s*" + SUPERSCRIPT})
example(rejects = "markdown_footnotes_quoted", path = "docs/guide.md", text = source_file("docs/guide.md", r"""| Index | Mode   |
| :---- | :----- |
| Dense | rows ¹ |

¹ Shapes open read-only.
"""))
example(accepts = "markdown_footnotes_quoted", path = "docs/guide.md", text = source_file("docs/guide.md", r"""| Index | Mode   |
| :---- | :----- |
| Dense | rows ¹ |

> ¹ Shapes open read-only.
"""))

MARKDOWN_COLORED_CHECK = r"✅|☑|✔️|^\s*([-*+]|[0-9]+\.)\s+\[(x|X)\]"

def _markdown_checks_monochrome(c):
    lines = c.lines()
    colored = [number for number in _unfenced_added_lines(c, "check")
               if re.search(MARKDOWN_COLORED_CHECK, without_code_spans(lines[number - 1]))]
    if not colored:
        return []
    return [c.deny(colored, "%s draws a colored check or a task box; write the monochrome ✔, as in ✔ __Lead-In:__ text:" % c.path())]

check("markdown_checks_monochrome", _markdown_checks_monochrome, paths = ["*.md"], view = "raw",
      patterns = {"fence": r"^\s*(```|~~~)", "check": MARKDOWN_COLORED_CHECK})
example(rejects = "markdown_checks_monochrome", path = "docs/guide.md", text = source_file("docs/guide.md", r"""- ✅ __Many Modalities:__ vectors, strings & shapes.
"""))
example(accepts = "markdown_checks_monochrome", path = "docs/guide.md", text = source_file("docs/guide.md", r"""- ✔ __Many Modalities:__ vectors, strings & shapes, while `✅` stays code.
"""))

def _markdown_alerts_absent(c):
    alerts = _unfenced_added_lines(c, "alert")
    if not alerts:
        return []
    return [c.deny(alerts, "%s opens a GitHub alert, which renders as a box only on GitHub; write a plain block quote, as in\n" % c.path() +
                   "> 🚧 Its interfaces may still change.:")]

check("markdown_alerts_absent", _markdown_alerts_absent, paths = ["*.md"], view = "raw",
      patterns = {"fence": r"^\s*(```|~~~)", "alert": r"(?i)^\s*>\s*\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]"})
example(rejects = "markdown_alerts_absent", path = "docs/guide.md", text = source_file("docs/guide.md", r"""> [!WARNING]
> Its interfaces may still change.
"""))
example(accepts = "markdown_alerts_absent", path = "docs/guide.md", text = source_file("docs/guide.md", r"""> 🚧 Its interfaces may still change.
"""))

def _markdown_sentences(text):
    """The sentences of a Markdown passage, where code spans, link targets and the stops of e.g. and i.e. end none."""
    text = re.sub(r"\]\([^)]*\)", "]", without_code_spans(text)).replace("e.g.", "eg").replace("i.e.", "ie").strip()
    stops = re.finditer(r"[.!?][\"')\]*_]*(\s+|$)", text)
    tail = text[stops[-1].end():] if stops else text
    return len(stops) + (1 if tail else 0)

def _markdown_quotes_stay_short(c):
    lines = c.lines()
    fenced = False
    groups = []
    for number in c.hit_lines(["fence", "quote"]):
        if c.has("fence", number):
            fenced = not fenced
        elif not fenced and groups and groups[-1][-1] == number - 1:
            groups[-1].append(number)
        elif not fenced:
            groups.append([number])
    reports = []
    for group in groups:
        if not [number for number in group if c.is_added(number)]:
            continue
        prose = []
        for number in group:
            line = lines[number - 1]
            if not c.has("note", number):
                prose.append(re.sub(r"^\s*>\s*", "", line).strip())
            elif len(line) > MARKDOWN_NOTE_BYTES:
                reports.append("line %d: a note of %d bytes" % (number, len(line)))
        text = " ".join([line for line in prose if line])
        sentences = _markdown_sentences(text)
        characters = len(re.sub("[\x80-\xbf]", "", re.sub(r"\]\([^)]*\)", "]", text)))
        if sentences > MARKDOWN_QUOTE_SENTENCES or characters > MARKDOWN_QUOTE_CHARACTERS:
            reports.append("line %d: a quote of %d sentences and %d characters" % (group[0], sentences, characters))
    if not reports:
        return []
    return [c.deny(reports, "%s writes a block quote longer than %d sentences or %d characters, or a note line over %d bytes;\n" %
                   (c.path(), MARKDOWN_QUOTE_SENTENCES, MARKDOWN_QUOTE_CHARACTERS, MARKDOWN_NOTE_BYTES) +
                   "say the rest in prose and keep quotes to a hardware line and short notes:")]

MARKDOWN_QUOTE_SENTENCES = 2
MARKDOWN_QUOTE_CHARACTERS = 320
MARKDOWN_NOTE_BYTES = 200

check("markdown_quotes_stay_short", _markdown_quotes_stay_short, paths = ["*.md"], view = "raw",
      patterns = {"fence": r"^\s*(```|~~~)", "note": MARKDOWN_NOTE, "quote": r"^\s*>"})
example(rejects = "markdown_quotes_stay_short", path = "docs/guide.md", text = source_file("docs/guide.md", r"""Open a database before the first transaction.

> `open_ram` persists the in-memory engine in a directory as one image.
> Every fallible C++ call returns a status, an expected value or a deferred call.
> A deferred C call returns once submitted, and its outcome is polled or waited on.
"""))
example(rejects = "markdown_quotes_stay_short", path = "docs/guide.md", text = source_file("docs/guide.md", r"""| Engine | Reads ¹ |
| :----- | :------ |
| NVMe   | 2.1 M   |

> ¹ Point reads of 4 KB values, each served from a cold drive with the page cache dropped before the run, the queue depth fixed at 64 per core, and every read checked against the value written before the run.
"""))
example(accepts = "markdown_quotes_stay_short", path = "docs/guide.md", text = source_file("docs/guide.md", r"""| Engine | Reads ¹ | Writes ² | Scans ³ |
| :----- | :------ | :------- | :------ |
| NVMe   | 2.1 M   | 0.9 M    | 14 GB/s |

> Measured on 2 AMD EPYC 9655 sockets with 8 Kioxia CM7 drives.
> ¹ Point reads of 4 KB values.
> ² Batched writes of 64 KB values.
> ³ Full scans over 1 TB.
"""))

def _markdown_readme_opens_with_lede(c):
    lines = c.lines()
    titled = False
    banner = False
    lede = []
    opening = 0
    end = 0
    for index in range(len(lines)):
        line = lines[index]
        end = index + 1
        if not line.strip():
            banner = False
            if lede:
                break
        elif lede:
            lede.append(line)
        elif banner:
            continue
        elif line.startswith("# ") and not titled:
            titled = True
        elif re.match(r"<|!\[|\[!\[|(---|\*\*\*|___)\s*$", line):
            # An HTML block or a badge row runs to the next empty line, as CommonMark reads it.
            banner = True
        elif re.match(r"#{1,6} |\||>|[-*+] |[0-9]+\. |```|~~~|    ", line):
            opening = end
            break
        else:
            lede.append(line)
    if not [number for number in c.added() if number <= end]:
        return []
    sentences = _markdown_sentences(" ".join(lede))
    if opening:
        reports = [opening]
    elif sentences > 3:
        reports = ["line %d: a lede of %d sentences" % (end, sentences)]
    else:
        return []
    return [c.deny(reports, "%s opens without a lede; after the title and badges, say in 1 to 3 sentences what the folder is\n" % c.path() +
                   "for and who reads it, before any heading, table, list or code:")]

check("markdown_readme_opens_with_lede", _markdown_readme_opens_with_lede, paths = ["README.md", "*/README.md"], view = "raw")
example(rejects = "markdown_readme_opens_with_lede", path = "include/@project_include_prefix@/README.md", text = source_file("include/@project_include_prefix@/README.md", r"""# Probe Headers

## Files

One line per header.
"""))
example(accepts = "markdown_readme_opens_with_lede", path = "include/@project_include_prefix@/README.md", text = source_file("include/@project_include_prefix@/README.md", r"""# Probe Headers

The probe headers hold one fixture per rule, for contributors.

## Files

One line per header.
"""))
example(accepts = "markdown_readme_opens_with_lede", path = "README.md", text = source_file("README.md", r"""<h1 align="center">Probe</h1>
<p align="center">
One Fixture per Rule
<br/>
<a href="https://example.com">Documentation</a>
</p>

---

Probe is a fixture for one rule.
It reads like a product page.

## Quickstart

Install it first.
"""))

check("docblock_brackets_match_content", _docblock_brackets_match_content, paths = ["*.ts", "*.mts", "*.js", "*.mjs", "*.cjs"],
      view = "raw", when = "always", patterns = COMMENT_BRACKETS)

def _denied(c, reports, message):
    """One verdict carrying the report lines under the message, or none when nothing was reported."""
    if not reports:
        return []
    return [c.deny(reports, message % c.path())]

def _prose_characters(text):
    """The width of a prose line as a reader sees it: UTF-8 continuations, `<tt>` tags and escapes count once."""
    text = re.sub("[\x80-\xbf]", "", text)
    text = re.sub("</?tt>", "`", text)
    return len(re.sub(r"\\[\\<>#@%]|&(lt|gt|amp|quot);", "x", text))

def _blocks_set_apart(c):
    reports = []
    for number in added_hit_lines(c, ["opener", "closer"]):
        if c.has("opener", number) and not c.has("above", number - 1):
            reports.append("line %d: no empty comment line above the block" % number)
        if c.has("closer", number) and not c.has("below", number + 1):
            reports.append("line %d: no empty comment line below the block" % number)
    return _denied(c, reports, "%s crams a @code or @verbatim block against its neighbors; keep one empty comment line\n" +
                               "            above the opener and below the closer:")

check("blocks_set_apart", _blocks_set_apart, paths = C_COMMENTED, view = "raw",
      patterns = {"opener": r"^\s*\*\s*@(verbatim|code(\{[^}]*\})?)\s*$", "closer": r"^\s*\*\s*@end(verbatim|code)\s*$",
                  "above": r"^\s*(\*\s*|/\*\*.*)$", "below": r"^\s*\*\s*(/)?\s*$"})
example(rejects = "blocks_set_apart", path = "include/probe.h", text = source_file("include/probe.h", r"""/**
 *  @brief Probes a value.
 *
 *  These run as standalone objects:
 *  @code{.py}
 *  probe(1)  # one call
 *  @endcode
 */
int probe(int value);
"""))
example(accepts = "blocks_set_apart", path = "include/probe.h", text = source_file("include/probe.h", r"""/**
 *  @brief Probes a value.
 *
 *  These run as standalone objects:
 *
 *  @verbatim
 *  Input   Output
 *  1       2
 *  @endverbatim
 *
 *  The table above lists one row per input.
 */
int probe(int value);
"""))

def _urls_behind_see(c):
    lines = c.lines()
    reports = []
    in_docblock = False
    in_code = False
    for number in c.hit_lines(["open", "code", "end", "close", "url"]):
        line = lines[number - 1]
        if c.has("open", number):
            in_docblock = True
        if in_docblock and c.has("code", number):
            in_code = True
        if in_docblock and c.has("end", number):
            in_code = False
            if c.has("close", number):
                in_docblock = False
            continue
        if in_docblock and not in_code and c.is_added(number) and c.has("url", number):
            if re.search(r"@see\s+https?://[^\s]+\s+[^*\s]", line):
                reports.append("line %d: title after the URL" % number)
            elif not re.search(r"@see\s", line):
                reports.append("line %d: URL outside an @see entry" % number)
        if in_docblock and c.has("close", number):
            in_docblock = False
            in_code = False
    return _denied(c, reports, "%s cites a URL outside a titled @see; write `@see Title: URL`:")

check("urls_behind_see", _urls_behind_see, paths = C_COMMENTED, view = "raw",
      patterns = dict(DOCBLOCK_EDGES, url = "https?://", code = r"^\s*(/\*\*|\*)\s*@(code|verbatim)", end = "@end(code|verbatim)"))
example(rejects = "urls_behind_see", path = "include/probe.h", text = source_file("include/probe.h", r"""/**
 *  @brief Probes a value.
 *
 *  Reference: https://example.com/probe
 */
int probe(int value);
"""))
example(rejects = "urls_behind_see", path = "include/probe.h", text = source_file("include/probe.h", r"""/**
 *  @brief Probes a value.
 *
 *  @see https://example.com/probe - the probe paper
 */
int probe(int value);
"""))
example(accepts = "urls_behind_see", path = "include/probe.h", text = source_file("include/probe.h", r"""/**
 *  @brief Probes a value.
 *
 *  @see The probe paper: https://example.com/probe
 *  @see A reference whose address runs past the prose width: https://example.com/a/very/long/path/to/the/reference/and/further/still
 *  @see https://example.com/untitled
 */
int probe(int value);
"""))

def _enumerators_documented_individually(c):
    lines = c.lines()
    reports = []
    collecting = False
    opened = 0
    docblock_end = 0
    enum_end = 0
    for number in c.hit_lines(["open", "close", "enum"]):
        if c.has("open", number):
            opened = number
            collecting = True
        if collecting and c.has("close", number):
            collecting = False
            docblock_end = number
        line = lines[number - 1]
        if number <= enum_end or not c.has("enum", number) or re.match(r"\s*(\*|/\*|//)", line) or re.search(r";\s*$", line):
            continue
        documentation = " " + " ".join(lines[opened - 1:number if collecting else docblock_end]) if opened else ""
        enum_doc = documentation if docblock_end >= number - 1 else ""
        documented = 0
        bare = 0
        touched = False
        names = []
        above_doc = False
        enum_end = len(lines) + 1
        for body in range(number, len(lines) + 1):
            text = lines[body - 1]
            if c.is_added(body):
                touched = True
            if re.search(r"\*/\s*$", text) and re.match(r"\s*(/\*\*|\*)", text):
                above_doc = True
                continue
            if re.match(r"\s*[A-Za-z_][A-Za-z0-9_]*\s*(=[^,]*)?,?\s*(//.*)?$", text) and "enum" not in text:
                names.append(re.match(r"\s*([A-Za-z0-9_]*)", text).group(1))
                if above_doc:
                    documented += 1
                else:
                    bare += 1
            if not re.match(r"\s*(/\*\*|\*)", text):
                above_doc = False
            if "}" in text:
                if touched and documented and bare:
                    reports.append("line %d: %d enumerators documented, %d bare" % (number, documented, bare))
                if touched and enum_doc != "":
                    listed = len([name for name in names if re.search("(^|[^A-Za-z0-9_])" + name + "([^A-Za-z0-9_]|$)", enum_doc)])
                    if listed >= 3:
                        reports.append("line %d: the type docblock lists %d of its enumerators" % (number, listed))
                enum_end = body
                break
    return _denied(c, reports, "%s documents enumerators unevenly; give every enumerator its own /** */ line,\n" +
                               "            and keep the type docblock to what the enum is for:")

check("enumerators_documented_individually", _enumerators_documented_individually, paths = C_COMMENTED, view = "raw", when = "always",
      patterns = dict(DOCBLOCK_EDGES, enum = "(^|[^A-Za-z0-9_])enum([^A-Za-z0-9_]|$)"))
example(rejects = "enumerators_documented_individually", path = "include/probe.h", text = source_file("include/probe.h", r"""/** Kinds of probe. */
typedef enum {

    /** Reads once. */
    probe_once_k = 0,
    probe_twice_k = 1,
} probe_kind_t;
"""))
example(rejects = "enumerators_documented_individually", path = "include/probe.h", text = source_file("include/probe.h", r"""/** Kinds of probe: probe_once_k, probe_twice_k and probe_never_k. */
typedef enum {
    probe_once_k = 0,
    probe_twice_k = 1,
    probe_never_k = 2,
} probe_kind_t;
"""))
example(accepts = "enumerators_documented_individually", path = "include/probe.h", text = source_file("include/probe.h", r"""/** Kinds of probe, by how often a probe reads its input. */
typedef enum {

    /** Reads once. */
    probe_once_k = 0,

    /** Reads twice. */
    probe_twice_k = 1,

    /** Never reads. */
    probe_never_k = 2,
} probe_kind_t;
"""))

def _code_block_names_language_and_closes(c):
    lines = c.lines()
    reports = []
    inside = False
    opener = 0
    opened = 0
    for number in c.hit_lines(["open", "code", "end", "fence", "close"]):
        line = lines[number - 1]
        added = c.is_added(number)
        if c.has("open", number):
            inside = True
            opener = number
            opened = 0
        if not inside:
            continue
        if c.has("code", number):
            opened = number
            if "@code" in line and (not re.search(r"@code\{\.[a-z]+\}", line) or "@code{.txt}" in line) and added:
                reports.append("line %d: @code without a language; plain text and formulas take @verbatim" % number)
        if re.search("@code.*@endcode", line) and added:
            reports.append("line %d: inline @code; use @c or backticks inside a sentence" % number)
        if c.has("end", number):
            opened = 0
        if c.has("fence", number) and added:
            reports.append("line %d: Markdown fence inside a docblock" % number)
        if c.has("close", number):
            if opened and any([c.is_added(touched) for touched in range(opener, number + 1)]):
                reports.append("line %d: block never closed by @endcode or @endverbatim" % opened)
            inside = False
    return _denied(c, reports, "%s has a malformed code block; write @code{.cpp} ... @endcode for code in that language,\n" +
                               "            @verbatim ... @endverbatim for formulas and plain text, never a Markdown fence:")

check("code_block_names_language_and_closes", _code_block_names_language_and_closes, paths = C_COMMENTED, view = "raw",
      when = "always", patterns = dict(DOCBLOCK_EDGES, fence = "```", **CODE_EDGES))
example(rejects = "code_block_names_language_and_closes", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** The comparator defines @code{.cpp} using is_transparent = void; @endcode to enable this. */
int probe(void);
"""))
example(accepts = "code_block_names_language_and_closes", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Lookups are heterogeneous, just like @c std::map and @c std::set<int>. */
int probe(void);
"""))
example(accepts = "code_block_names_language_and_closes", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""struct probe_t {

    /** Grows the storage, keeping the identifier space from @c id_space in step. */
    void resize(int count) noexcept { id_space(count); }

    /** The identifier space. */
    int id_space(int count) noexcept;
};

/** Types whose alignment fits @c max_align_t. */
template <typename type_>
concept an_aligned_type = requires(type_ value) { alignof(type_) <= alignof(max_align_t); };
"""))
example(rejects = "code_block_names_language_and_closes", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Shows usage.
 *
 *  @code
 *  probe();
 *  @endcode
 */
int probe(void);
"""))
example(rejects = "code_block_names_language_and_closes", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Shows usage.
 *
 *  @code{.c}
 *  probe();
 */
int probe(void);
"""))
example(accepts = "code_block_names_language_and_closes", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Shows usage.
 *
 *  @code{.c}
 *  int const result = probe(); // a code line may run past the prose limit when it has to, like this one
 *  @endcode
 */
int probe(void);
"""))
example(accepts = "code_block_names_language_and_closes", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""#define probe_(name)                                                                                   \
    /* Short note inside a macro body. */                                                             \
    int name(void)
"""))
example(accepts = "code_block_names_language_and_closes", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""static inline int probe(int first, int second, int third) {
    return probe_call(first, second, third,
                         /*output_scale=*/1.0f, /*accumulate=*/0, /*stream=*/0, /*reserved=*/0, /*flags=*/0);
}
"""))

def _tables_inside_verbatim(c):
    lines = c.lines()
    reports = []
    inside = False
    verbatim = False
    code = False
    closed_at = 0
    for number in c.hit_lines(["comment", "verbatim", "endverbatim", "code", "endcode", "close", "row", "markup"]):
        line = lines[number - 1]
        added = c.is_added(number)
        if c.has("comment", number):
            inside = True
            verbatim = False
            code = False
        if not inside:
            continue
        if c.has("verbatim", number):
            if closed_at and number - closed_at <= 2 and added:
                reports.append("line %d: a second @verbatim right after the last; keep one block with an empty line inside" % number)
            verbatim = True
            continue
        if c.has("endverbatim", number):
            verbatim = False
            closed_at = number
            continue
        if c.has("code", number):
            code = True
        if c.has("endcode", number):
            code = False
            continue
        if not code and added:
            if (not verbatim and c.has("row", number) and not re.search(r"\\\s*$", line) and
                not re.match(r"\s*\*\s+(- |[0-9]+\. |@)", line)):
                reports.append("line %d: table row outside @verbatim" % number)
            if verbatim and c.has("markup", number):
                reports.append("line %d: markup inside @verbatim prints literally" % number)
        if c.has("close", number):
            inside = False
    return _denied(c, reports, "%s lays out a table outside @verbatim or marks up text inside it; wrap aligned rows in\n" +
                               "            @verbatim ... @endverbatim, with no backticks or @c inside:")

check("tables_inside_verbatim", _tables_inside_verbatim, paths = C_COMMENTED, view = "raw",
      patterns = {"comment": r"^\s*/\*", "verbatim": "@verbatim", "endverbatim": "@endverbatim", "code": "@code", "endcode": "@endcode",
                  "close": r"\*/", "row": r"^\s*\*\s.*[^\s*]   +[^\s]", "markup": r"`|@(c|p|b)\s"})
example(rejects = "tables_inside_verbatim", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Compares the types.
 *
 *      Type          Speed
 *      double        1.0x
 */
int probe(void);
"""))
example(rejects = "tables_inside_verbatim", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Compares the types.
 *
 *  @verbatim
 *  Type                Speed
 *  `boost::float128`   91x
 *  @endverbatim
 */
int probe(void);
"""))
example(rejects = "tables_inside_verbatim", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Lists the variables.
 *
 *  @verbatim
 *  PROBE_SEED=N        - RNG seed
 *  @endverbatim
 *
 *  @verbatim
 *  PROBE_BUDGET_SECS=N - Time budget
 *  @endverbatim
 */
int probe(void);
"""))

def _fields_on_labelled_lines(c):
    lines = c.lines()
    reports = []
    inside = False
    verbatim = False
    for number in c.hit_lines(["comment", "code", "end", "close", "fields"]):
        if c.has("comment", number):
            inside = True
            verbatim = False
        if not inside:
            continue
        if c.has("code", number):
            verbatim = True
        if not verbatim and c.is_added(number) and c.has("fields", number):
            reports.append("line %d: %s" % (number, lines[number - 1]))
        if c.has("end", number):
            verbatim = False
        if c.has("close", number):
            inside = False
    return _denied(c, reports, "%s separates fields with pipes; give each field its own Label: value line:")

check("fields_on_labelled_lines", _fields_on_labelled_lines, paths = C_COMMENTED, view = "raw",
      patterns = {"comment": r"^\s*/\*", "code": "@(verbatim|code)", "end": "@end(verbatim|code)", "close": r"\*/",
                  "fields": r"[A-Za-z]: [^|]* \| [A-Z][A-Za-z ]*: "})
example(rejects = "fields_on_labelled_lines", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Lookup: heterogeneous | Copy: Trivial | Memory: Stack */
int probe(void);
"""))

PIPE_TABLE_ROW = r"^\s*(\*|//[/!]?|#)\s+\|.*\|\s*$"

check("tables_aligned_not_piped", view = "raw", patterns = {"pipe": PIPE_TABLE_ROW},
      paths = C_COMMENTED + ["*.py", "*.pyi", "*.rs", "*.go", "*.swift", "*.zig", "*.mojo", "*.js", "*.mjs", "*.cjs", "*.ts",
                             "*.mts", "*.java", "*.kt", "*.cs", "*.sh", "*.cmake", "CMakeLists.txt"],
      message = "{path} draws a pipe table in a comment; pipe tables belong only in Markdown, so align plain\n" +
                "            columns with spaces, indented 4 past the prose, as in `*      Instruction   Notes`:")
example(rejects = "tables_aligned_not_piped", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Lists the instructions.
 *
 *  | Instruction | Notes |
 *  | lxsihzx | Load f16 → VSR, zero-extended |
 */
int probe(void);
"""))
example(rejects = "tables_aligned_not_piped", path = "python/probe.py", text = source_file("python/probe.py", r"""# | Kernel | Notes |
# | dots | Inner products |
"""))
example(accepts = "tables_aligned_not_piped", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Lists the instructions.
 *
 *  @verbatim
 *  Instruction   Notes
 *  lxsihzx       Load f16 → VSR, zero-extended
 *  xscvhpdp      Convert half → double precision
 *  @endverbatim
 */
int probe(void);
"""))
example(accepts = "tables_aligned_not_piped", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""static inline int probe(int count) {
    // The loop below replaces a vector compare that is only available for narrower integers:
    //
    //      int total = 0;
    //      for (int index = 0; index < count; index++) {
    //          total += index;
    //      }
    return count;
}
"""))
example(accepts = "tables_aligned_not_piped", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Probes a value.
 *
 *  @code{.cpp}
 *  std::printf("Hi from thread %zu\n", index);
 *  @endcode
 */
static inline int probe(int count) {
    // ! The decrement must come after the task is executed, because the release ordering chains
    // ! every contributor's writes into the last one.
    // ? A plain note follows the marked one without merging into it.
    return count;
}
"""))
example(accepts = "tables_aligned_not_piped", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  Tests: Baseline probing, growth and tombstone reuse on the cheapest possible key.
 *  Lookup: exact key only.
 *  Memory: stack.
 */
int probe(void);
"""))
example(accepts = "tables_aligned_not_piped", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Packs two nibbles per byte.
 *
 *  Layout: [high nibble : low nibble].
 *  Range per element: [0, 15].
 */
int probe(void);
"""))
example(accepts = "tables_aligned_not_piped", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Packs two nibbles per byte.
 *
 *  Elements are zero-extended to u8.
 *  Arithmetic then runs in u8 lanes.
 */
int probe(void);
"""))

def _prose_comment_width(c):
    lines = c.lines()
    reports = []
    inside = False
    in_code = False
    for number in c.hit_lines(["single", "comment", "code", "end", "close", "wide"]):
        text = lines[number - 1]
        if not inside and c.has("single", number):
            continue
        if c.has("comment", number):
            inside = True
            in_code = False
        prose = inside or re.match(r"\s*//", text) != None
        if inside and c.has("code", number):
            in_code = True
        if inside and c.has("end", number):
            in_code = False
        if inside and c.has("close", number):
            inside = False
        if not prose or in_code or not c.is_added(number) or not c.has("wide", number) or re.search("https?://", text):
            continue
        width = _prose_characters(re.sub(r"\s*\\$", "", text, 1))
        if width > 100:
            reports.append("line %d: %d columns" % (number, width))
    return _denied(c, reports, "%s writes prose past 100 columns; rewrite the sentence to fit, code alone may reach 120:")

check("prose_comment_width", _prose_comment_width, paths = C_COMMENTED, view = "raw",
      patterns = dict(CODE_EDGES, single = r"^\s*/\*([^*]|\*[^/])*\*/\s*[^\s\\]", comment = r"^\s*/\*", close = r"\*/", wide = ".{101}"))
example(rejects = "prose_comment_width", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** A sentence that keeps going well past the prose limit of one hundred columns, and then some more. */
int probe(void);
"""))
example(accepts = "prose_comment_width", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** A formula Σᵢ √xᵢ × yᵢ counts characters rather than bytes, so this line fits the limit here. */
int probe(void);
"""))
example(rejects = "prose_comment_width", path = "probe.hip", text = source_file("probe.hip", r"""/** A sentence that keeps going well past the prose limit of one hundred columns, and then some more. */
int probe(void);
"""))

def _commented_lines(c, last):
    """The lines a comment holds: each block from a `comment` hit through its first `close`, and each `slashes` line."""
    commented = []
    opener = 0
    for number in c.hit_lines(["comment", "close", "slashes"]):
        if opener:
            if c.has("close", number):
                commented.extend(range(opener, number + 1))
                opener = 0
        elif c.has("comment", number) and not c.has("close", number):
            opener = number
        elif c.has("comment", number) or c.has("slashes", number):
            commented.append(number)
    if opener:
        commented.extend(range(opener, last + 1))
    return commented

def _prose_paragraph_filled(c):
    lines = c.lines()
    reports = []
    held = []
    inside = False
    in_code = False
    previous_flowing = False
    previous_kind = ""
    previous_marker = ""
    previous = 0
    for number in _commented_lines(c, len(lines)):
        # A line outside every comment ends the paragraph, and nothing continues across it.
        if number > previous + 1:
            reports.extend(paragraph_room(c, held, _prose_characters))
            held = []
            previous_flowing = False
        previous = number
        text = lines[number - 1]
        opens = c.has("comment", number)
        if opens:
            inside = True
            in_code = False
        slashed = not inside and c.has("slashes", number)
        if inside and c.has("code", number):
            in_code = True
        body = re.sub(r"\s*\*/\s*$", "", text, 1)
        body = re.sub(r"^\s*(/\*\*?|\*|///?)\s*", "", body, 1)
        marker = ""
        note = re.match(r"[?!]\s+", body)
        if note != None:
            marker = body[0]
            body = body[len(note.group(0)):]
        flowing = ((inside or slashed) and not in_code and body != "" and not body.startswith("|") and not c.has("url", number) and
                   not re.search(r"[^\s]   *[^\s]", body) and not c.has("end", number) and not c.has("indented", number))
        # An inline tag like `@c name` mid-sentence wraps like a word; only block tags open a paragraph.
        continues = (flowing and (not re.match(r"(@|- |[0-9]+\. |[A-Z][A-Za-z]*( [A-Za-z]+)?( [A-Za-z]+)?: )", body) or
                                  re.match(r"@(a|b|c|e|p|ref)\s", body)) and not opens)
        kind = "slashed" if slashed else "block"
        if not (continues and previous_flowing and previous_kind == kind and previous_marker == marker):
            reports.extend(paragraph_room(c, held, _prose_characters))
            held = []
        if flowing:
            held.append([number, body, _prose_characters(text)])
        previous_flowing = flowing and not c.has("close", number) and not c.has("colon", number) and not c.has("url", number)
        previous_kind = kind
        previous_marker = marker
        if inside and c.has("end", number):
            in_code = False
        if inside and c.has("close", number):
            inside = False
    reports.extend(paragraph_room(c, held, _prose_characters))
    return _denied(c, reports, "%s leaves a prose line underfilled; it breaks a sentence while the next word fits\n" +
                               "            under the paragraph's widest line, so pull the word up or re-flow:")

check("prose_paragraph_filled", _prose_paragraph_filled, paths = C_COMMENTED, view = "raw", when = "always",
      patterns = dict(CODE_EDGES, comment = r"^\s*/\*", close = r"\*/", slashes = r"^\s*//", url = "https?://",
                      indented = r"^\s*//\s{4,}", colon = r":\s*(\*/)?\s*$"))
example(rejects = "prose_paragraph_filled", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Quantization keeps i16 from saturating, as the worst pair sum stays below the limit, and then
 *  XOR-0x80 turns signed queries
 *  unsigned before the u8 dot product. */
int probe(void);
"""))
example(rejects = "prose_paragraph_filled", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** The executor owns every queue it spawns and the scratch arenas each worker claims, so it can
 *  spawn into a
 *  @c kernel_table the process keeps for its whole lifetime, without asking the caller again. */
int probe(void);
"""))
example(accepts = "prose_paragraph_filled", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** The executor owns every queue it spawns and the scratch arenas each worker claims, so it can
 *  spawn into the arena tables the process keeps for its whole lifetime, reading through
 *  @c kernel_table_of_the_process_cache before it asks the caller again. */
int probe(void);
"""))
example(accepts = "prose_paragraph_filled", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Quantization keeps i16 from saturating, as the worst pair
 *  sum stays below the limit, and then XOR-0x80 turns signed
 *  queries unsigned before the u8 dot product runs. */
int probe(void);
"""))
example(accepts = "prose_paragraph_filled", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Quantization keeps i16 from saturating, as the worst pair sum stays below the limit, and
 *      XOR-0x80 turns signed queries unsigned.
 *
 *  The two steps are:
 *  - @c quantize_k scales the values.
 *  - @c correct_k removes the bias.
 */
int probe(void);
"""))

def _defined_macro(text):
    """The macro name a `#define` line defines."""
    return re.sub("[^A-Za-z0-9_].*$", "", re.sub(r"^#\s*define\s+", "", text, 1), 1)

def _macro_docs_use_docblocks(c):
    lines = c.lines()
    last = len(lines)
    reports = []
    skip = 0
    closers = c.hit_lines("close")
    for line in c.hit_lines("plain"):
        if line <= skip:
            continue
        following = [candidate for candidate in closers if candidate >= line]
        closing = following[0] if following else last + 1
        skip = closing
        if not any([c.is_added(candidate) for candidate in range(line, min(closing, last) + 1)]):
            continue
        next_line = last + 1
        for candidate in range(closing + 1, last + 1):
            if not c.has("blank", candidate):
                next_line = candidate
                break
        target = lines[next_line - 1] if next_line <= last else ""
        macro = ""
        if re.match(r"#\s*define\s+[A-Za-z_]", target):
            macro = _defined_macro(target)
        elif re.match(r"#\s*if", target):
            depth = 0
            names = 0
            consistent = True
            scanned = last + 1
            for candidate in range(next_line, last + 1):
                text = lines[candidate - 1]
                if re.match(r"#\s*if", text):
                    depth += 1
                elif re.match(r"#\s*endif", text):
                    depth -= 1
                    if depth == 0:
                        scanned = candidate
                        break
                elif depth == 1 and re.match(r"#\s*define\s+[A-Za-z_]", text):
                    name = _defined_macro(text)
                    if names == 0:
                        macro = name
                    elif name != macro:
                        consistent = False
                    names += 1
                elif (depth == 1 and not c.has("blank", candidate) and not re.match(r"#\s*(elif|else|error|warning)", text) and
                      not re.match(r"\s*(//|/\*|\*)", text)):
                    consistent = False
            if not consistent or scanned - next_line > 40:
                macro = ""
        if macro != "":
            reports.append("line %d: documents %s, so it opens with /**" % (line, macro))
    return _denied(c, reports, "%s explains a macro in a plain /* */ comment; make it a /** */ docblock so Doxygen\n" +
                               "            attaches it to the macro:")

check("macro_docs_use_docblocks", _macro_docs_use_docblocks, paths = C_COMMENTED, view = "raw", when = "always",
      patterns = {"plain": r"^/\*([^*]|$)", "close": r"\*/", "blank": r"^\s*$"})
example(rejects = "macro_docs_use_docblocks", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/* True when the compiler supports multi-argument subscripts. */
#if defined(__cpp_multidimensional_subscript)
#define PROBE_SUBSCRIPT_ 1
#else
#define PROBE_SUBSCRIPT_ 0
#endif
"""))
example(accepts = "macro_docs_use_docblocks", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** True when the compiler supports multi-argument subscripts. */
#if defined(__cpp_multidimensional_subscript)
#define PROBE_SUBSCRIPT_ 1
#else
#define PROBE_SUBSCRIPT_ 0
#endif

/* Silences a warning that the macros below would otherwise trigger under Clang. */
#if defined(__clang_major__)
#pragma clang diagnostic push
#define PROBE_FIRST_ 1
#endif
"""))

RECORD_KEYWORD = r"(^|[^A-Za-z0-9_])(class|struct|union|enum)([^A-Za-z0-9_]|$)"
NAMESPACE_KEYWORD = r"(^|[^A-Za-z0-9_])namespace([^A-Za-z0-9_]|$)"

def _without_block_comments(code):
    """The code with each closed `/* */` span removed and an unclosed one cut off, and whether one stays open."""
    for _ in range(len(code)):
        start = code.find("/*")
        if start < 0:
            break
        rest = code[start + 2:]
        closing = rest.find("*/")
        if closing < 0:
            return [code[:start], True]
        code = code[:start] + rest[closing + 2:]
    return [code, False]

def _file_scope_comments_use_blocks(c):
    if not c.hits("slashes"):
        return []
    reports = []
    in_block = False
    continued = False
    run_start = 0
    run_touched = False
    kind = {}
    depth = 0
    statement = ""

    def report(start, next_code):
        directive = next_code == "" or re.match(r"\s*#\s*(if|else|elif|endif|pragma|include|error|undef)", next_code) != None
        return "line %d: use %s instead of // here" % (start, "/* */" if directive else "/** */")

    for number, text in enumerate(c.lines(), 1):
        if in_block:
            if "*/" in text:
                in_block = False
            continue
        if continued:
            continued = c.has("continued", number)
            continue
        if c.has("slashes", number) and not c.has("tooling", number):
            if not run_start and kind.get(depth, "") != "code" and kind.get(depth, "") != "record":
                run_start = number
                run_touched = False
            if run_start and c.is_added(number):
                run_touched = True
            continue
        if c.has("blank", number):
            if run_start:
                if run_touched:
                    reports.append(report(run_start, ""))
                run_start = 0
            continue
        if run_start:
            if run_touched:
                reports.append(report(run_start, text))
            run_start = 0
        if c.has("directive", number):
            continued = c.has("continued", number)
            continue
        code = re.sub("\"([^\"\\\\]|\\\\.)*\"|'([^'\\\\]|\\\\.)*'", "", text)
        code = re.sub("//.*$", "", code, 1)
        stripped = _without_block_comments(code)
        code = stripped[0]
        if stripped[1]:
            in_block = True
        code = re.sub(r"alignas\([^)]*\)", "", code)
        statement = statement + " " + code
        for found in re.findall("[{};]", code):
            if found == "{":
                depth += 1
                if kind.get(depth - 1, "") == "code":
                    kind[depth] = "code"
                elif re.search(RECORD_KEYWORD, statement) and ")" not in statement:
                    kind[depth] = "record"
                elif re.search(NAMESPACE_KEYWORD + r"|(^|[^A-Za-z0-9_])extern\s*(\{|$)", statement):
                    kind[depth] = "scope"
                else:
                    kind[depth] = "code"
            elif found == "}" and depth > 0:
                kind.pop(depth, None)
                depth -= 1
            statement = ""
    return _denied(c, reports, "%s writes a // comment outside a function body; document the next declaration with\n" +
                               "            /** */, or explain a preprocessor block or a section with /* */:")

check("file_scope_comments_use_blocks", _file_scope_comments_use_blocks, paths = C_COMMENTED, view = "raw",
      patterns = {"slashes": r"^\s*//", "tooling": r"^\s*//\s*(clang-format|IWYU|NOLINT)", "blank": r"^\s*$",
                  "directive": r"^\s*#", "continued": r"\\$"})
example(rejects = "file_scope_comments_use_blocks", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""// EM_JS expands to an empty-parameter-list declaration, tripping -Wstrict-prototypes.
#if defined(__clang_major__)
#pragma clang diagnostic push
#endif
"""))
example(rejects = "file_scope_comments_use_blocks", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""// Probes a value.
int probe(void);
"""))
example(rejects = "file_scope_comments_use_blocks", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""extern "C" {

// Probes a value.
int probe(void);
}
"""))
example(accepts = "file_scope_comments_use_blocks", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/*  EM_JS expands to an empty-parameter-list declaration, which trips -Wstrict-prototypes under
 *  Clang. */
#if defined(__clang_major__)
#pragma clang diagnostic push
#endif

namespace @project_namespace@ {

static inline int probe(void) {
    // A note inside a body stays a line comment.
    return 0;
}

} // namespace @project_namespace@
"""))

def _region_note_above_pragma(c):
    if not c.hits("note"):
        return []
    lines = c.lines()
    reports = []
    pending_line = 0
    pending_opener = 0
    note_closed = False
    opener_line = 0
    indented_allowed = False
    guard = ""
    depth = 0
    for number, line in enumerate(lines, 1):
        if pending_line:
            if not note_closed:
                if c.has("close", number):
                    note_closed = True
                continue
            if c.has("blank", number):
                continue
            if not c.has("directive", number) and c.is_added(pending_line):
                reports.append("line %d: note inside the section opened on line %d" % (pending_line, pending_opener))
            pending_line = 0
        if c.has("region", number):
            opener_line = number
            indented_allowed = True
            guard = ""
            continue
        if c.has("conditional", number) and not opener_line:
            opener_line = number
            indented_allowed = False
            depth = 1
            prefix = re.match(r"#\s*ifndef\s+", line)
            if prefix == None:
                prefix = re.match(r"#\s*if\s+!defined\(", line)
            guard = re.sub(r"[\s)].*$", "", line[prefix.end():], 1) if prefix != None else ""
            continue
        if opener_line and guard != "" and re.match(r"#\s*define\s+" + re.escape(guard) + r"(\s|$)", line):
            opener_line = 0
            guard = ""
            continue
        if opener_line and not indented_allowed and re.match(r"\s*#\s*if", line):
            depth += 1
        if opener_line and not indented_allowed and re.match(r"\s*#\s*endif", line):
            depth -= 1
            if depth == 0:
                opener_line = 0
                continue
        if opener_line and (c.has("blank", number) or c.has("directive", number)):
            guard = ""
            continue
        if (opener_line and c.has("note" if indented_allowed else "flush_note", number) and not c.has("label", number)):
            pending_line = number
            pending_opener = opener_line
            note_closed = c.has("close", number)
            opener_line = 0
            continue
        opener_line = 0
    return _denied(c, reports, "%s opens a section with a note inside it; move the note above the #pragma region or #if line:")

check("region_note_above_pragma", _region_note_above_pragma, paths = C_COMMENTED, view = "raw",
      patterns = {"note": r"^\s*/\*([^*]|$)", "flush_note": r"^/\*([^*]|$)", "close": r"\*/", "blank": r"^\s*$", "directive": r"^\s*#",
                  "region": r"^\s*#pragma\s+region", "conditional": r"^#\s*if(n?def)?[\s(!]",
                  "label": r"^\s*/\*\s+[A-Z][A-Za-z-]*( [A-Za-z-]+)?( [A-Za-z-]+)?( [A-Za-z-]+)?:\s"})
example(rejects = "region_note_above_pragma", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""#if PROBE_TARGET_WFET

/*  WFET has no MSVC intrinsic, so the timed waiter is inline-assembly only. */
int probe(void);

#endif // PROBE_TARGET_WFET
"""))
example(rejects = "region_note_above_pragma", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""#if PROBE_TARGET_RELAXED
#if defined(__clang_major__)
#pragma clang attribute push(__attribute__((target("relaxed-simd"))), apply_to = function)
#endif

/*  The relaxed dot product forms pairwise products of signed and 7-bit bytes. */
int probe(void);

#endif // PROBE_TARGET_RELAXED
"""))
example(accepts = "region_note_above_pragma", path = "include/@project_include_prefix@/probe.h", text = r"""/**
 *  @file include/@project_include_prefix@/probe.h
 *  @author Selftest
 *  @date January 1, 2026
 *  @brief One staged fixture for one rule.
 */
#ifndef PROBE_H_
#define PROBE_H_

/*  The probe family has one kernel. */
int probe(void);

#endif // PROBE_H_
""")
example(accepts = "region_note_above_pragma", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/*  Debugging and testing. */
#if !defined(PROBE_DEBUG)
#define PROBE_DEBUG 0
#define PROBE_TRACE 0
#endif

#if PROBE_TARGET_EMSCRIPTEN
#include <emscripten.h>

/*  The probes trip strict-prototype warnings, silenced for this block alone. */
#if defined(__clang_major__)
#pragma clang diagnostic push
#endif

/*  Loads: plain and acquire. */

int probe(void);
#endif // PROBE_TARGET_EMSCRIPTEN
"""))
example(accepts = "region_note_above_pragma", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/*  WFET has no MSVC intrinsic, so the timed waiter is inline-assembly only. */
#if PROBE_TARGET_WFET
int probe(void) {
#if PROBE_TARGET_X86
    /* The x86 path pauses instead. */
    return 1;
#endif
    return 0;
}
#endif // PROBE_TARGET_WFET
"""))
example(rejects = "region_note_above_pragma", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""#pragma region Platform Capabilities

/*  Layer 2 is capabilities, each answering exactly one question. */
int probe_first(void);
int probe_second(void);
int probe_third(void);
int probe_fourth(void);
int probe_fifth(void);
int probe_sixth(void);
int probe_seventh(void);
int probe_eighth(void);
int probe_ninth(void);
int probe_tenth(void);
int probe_eleventh(void);
int probe_twelfth(void);
int probe_thirteenth(void);
int probe_fourteenth(void);
int probe_fifteenth(void);
int probe_sixteenth(void);
int probe_seventeenth(void);
int probe_eighteenth(void);
int probe_nineteenth(void);
int probe_twentieth(void);
int probe_twenty_first(void);
int probe_twenty_second(void);
int probe_twenty_third(void);
int probe_twenty_fourth(void);
int probe_twenty_fifth(void);
int probe_twenty_sixth(void);
int probe_twenty_seventh(void);
int probe_twenty_eighth(void);
int probe_twenty_ninth(void);
int probe_thirtieth(void);

#pragma endregion Platform Capabilities
"""))
example(accepts = "region_note_above_pragma", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/*  Layer 2 is capabilities, each answering exactly one question.
 *
 *  Every one derives from Layer 1. */
#pragma region Platform Capabilities

int probe_first(void);
int probe_second(void);
int probe_third(void);
int probe_fourth(void);
int probe_fifth(void);
int probe_sixth(void);
int probe_seventh(void);
int probe_eighth(void);
int probe_ninth(void);
int probe_tenth(void);
int probe_eleventh(void);
int probe_twelfth(void);
int probe_thirteenth(void);
int probe_fourteenth(void);
int probe_fifteenth(void);
int probe_sixteenth(void);
int probe_seventeenth(void);
int probe_eighteenth(void);
int probe_nineteenth(void);
int probe_twentieth(void);
int probe_twenty_first(void);
int probe_twenty_second(void);
int probe_twenty_third(void);
int probe_twenty_fourth(void);
int probe_twenty_fifth(void);
int probe_twenty_sixth(void);
int probe_twenty_seventh(void);
int probe_twenty_eighth(void);
int probe_twenty_ninth(void);
int probe_thirtieth(void);

#pragma endregion Platform Capabilities
"""))

def _include_comment_above(c):
    reports = ["line %d: comment below the include on line %d" % (hit.line, hit.line - 1) for hit in c.hits("comment")
               if c.has("include", hit.line - 1)]
    return _denied(c, reports, "%s puts a comment below an #include; move it above the include it describes:")

check("include_comment_above", _include_comment_above, paths = C_COMMENTED, view = "raw",
      patterns = {"comment": r"^\s*(/\*|//)", "include": r"^\s*#\s*include"})

C_LIBRARY_HEADERS = ["cassert", "cctype", "cerrno", "cfenv", "cfloat", "cinttypes", "climits", "clocale", "cmath", "csetjmp",
                     "csignal", "cstdarg", "cstddef", "cstdint", "cstdio", "cstdlib", "cstring", "ctime", "cuchar", "cwchar", "cwctype"]
PLATFORM_HEADERS = ["dirent.h", "dlfcn.h", "errno.h", "fcntl.h", "ftw.h", "poll.h", "pthread.h", "sched.h", "signal.h", "stdio.h",
                    "stdlib.h", "string.h", "math.h", "ctype.h", "time.h", "unistd.h", "io.h", "windows.h", "bcrypt.h", "malloc.h"]
INCLUDE_GROUP_LABELS = ["", "C-library", "platform", "C++-standard", "external", "sibling", "own"]
INCLUDE_LINE = "^\\s*#\\s*include\\s*[<\"]"

def _include_groups(c):
    if not c.hits("include"):
        return []
    project = c.setting("project_include_prefix") or ""
    siblings = c.setting("sibling_projects")
    path = c.path()
    lines = c.lines()
    public = "^(c|cpp|include)/" + project + "/"
    reports = []
    labels = INCLUDE_GROUP_LABELS
    guard = ""
    depth = 0
    level = 0
    counted = {}
    block = 0
    previous = 0
    seen = 0
    for number in c.hit_lines("directive"):
        # The lines since the last directive hold no include, so they close the group, and the first that is not
        # blank ends the wait for the guard's #define.
        if number > seen + 1:
            for gap in range(seen + 1, number):
                if guard == "" or not c.has("blank", gap):
                    guard = ""
                    break
            if block:
                previous = block
            block = 0
        seen = number
        line = lines[number - 1]
        fields = line.split()
        if guard != "" and fields:
            if fields[0] == "#define" and len(fields) > 1 and fields[1] == guard:
                depth -= 1
                counted[level] = 0
            guard = ""
        if c.has("conditional", number):
            depth += 1
            level += 1
            counted[level] = 1
            guard = fields[1] if fields[0] == "#ifndef" and len(fields) > 1 else ""
        if c.has("endif", number):
            depth -= counted.get(level, 0)
            level -= 1
        if not c.has("include", number):
            continue
        # CPython requires `Python.h` before any standard header, so it leads the file as a group of its own.
        if re.search(r"[<\"]Python\.h[>\"]", line):
            following = lines[number] if number < len(lines) else ""
            if (c.is_added(number) or c.is_added(number + 1)) and re.search(INCLUDE_LINE, following):
                reports.append("line %d: <Python.h> shares its group; follow it with a blank line" % (number + 1))
            continue
        quoted = re.search("include\\s*\"", line) != None
        header = re.sub("[>\"].*$", "", re.sub("^[^<\"]*[<\"]", "", line, 1), 1)
        root = re.sub(r"[/.].*$", "", header, 1)
        touched = c.is_added(number)
        if root == project:
            rank = 6
        elif header in C_LIBRARY_HEADERS:
            rank = 1
        elif header in PLATFORM_HEADERS or re.match("(sys|linux|arpa|netinet|asm)/", header):
            rank = 2
        elif not re.search(r"[/.]", header):
            rank = 3
        elif root in siblings:
            rank = 5
        else:
            rank = 4
        if quoted and rank != 5 and rank != 6:
            directory = re.sub("[^/]*$", "", path, 1)
            found = ""
            # `dir/../` collapses, so a file one directory down finds a header beside its parent.
            beside = directory + header
            for _ in range(len(beside)):
                collapsed = re.sub(r"[^/.][^/]*/\.\./", "", beside, 1)
                if collapsed == beside:
                    break
                beside = collapsed
            if touched and c.read("index", beside) != None:
                found = beside
            elif touched:
                # A name both public and private, like `cpp/<project>/x.hpp` beside `src/x.hpp`, is the private one.
                for candidate in c.files("index", [header, "*/" + header]):
                    if found == "" or re.search(public, found):
                        found = candidate
            if touched and found == "":
                reports.append("line %d: \"%s\" is not in this repository - write <%s>" % (number, header, header))
            prefix = re.match(public, found)
            if prefix != None:
                reports.append("line %d: \"%s\" is a public header - write \"%s\"" %
                               (number, header, found[len(prefix.group(0)) - len(project) - 1:]))
            rank = 6
        if touched and quoted and rank != 6:
            reports.append("line %d: \"%s\" is a %s header - write <%s>" % (number, header, labels[rank], header))
        if touched and not quoted and rank == 6:
            reports.append("line %d: <%s> is an own header - write \"%s\"" % (number, header, header))
        if depth != 0:
            continue
        if touched and block and rank != block:
            reports.append("line %d: a %s header shares its group with %s ones" % (number, labels[rank], labels[block]))
        if touched and not block and rank < previous:
            reports.append("line %d: a %s group follows a %s group" % (number, labels[rank], labels[previous]))
        if not block:
            block = rank
    if not reports:
        return []
    return [c.deny(reports, ("%s misgroups its includes - <Python.h> alone, C library, platform, C++ standard, external, <sibling/...>,\n" +
                             "            then \"%s/...\", each group separated by a blank line:") % (path, project))]

check("include_groups", _include_groups, paths = C_COMMENTED, view = "raw",
      patterns = {"include": INCLUDE_LINE, "directive": r"^\s*#", "conditional": r"^\s*#\s*if", "endif": r"^\s*#\s*endif",
                  "blank": r"^\s*$"})
example(rejects = "include_groups", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""#include <cstdint>
#include <span>
"""))
example(accepts = "include_groups", path = "python/probe.h", text = source_file("python/probe.h", r"""#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <math.h>
#include <string.h>
"""))
example(rejects = "include_groups", path = "python/probe.h", text = source_file("python/probe.h", r"""#include <Python.h>
#include <string.h>
"""))
example(accepts = "include_groups", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""#include <cstdint>

#include <sys/types.h>

#include <span>

#include <fmt/core.h>

#include <@sibling_projects@/types.hpp>

#include "@project_include_prefix@/probe_internal.h"
"""))
example(rejects = "include_groups", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""#include <@project_include_prefix@/probe_internal.h>
"""))
example(rejects = "include_groups", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""#include "@sibling_projects@/types.hpp"
"""))
example(rejects = "include_groups", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""#include "probe_internal.h"
"""))
example(accepts = "include_groups", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""#include <span>
#if defined(PROBE_EXTRAS)
#include <cstdint>
#endif
"""))
example(rejects = "include_groups", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""#if defined(PROBE_EXTRAS)
#include <io.h>
#endif
#include <span>
#include <cstdint>
"""))
example(rejects = "include_groups", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""#ifndef PROBE_H_
#define PROBE_H_
#include <span>
#include <cstdint>
#endif
"""))
example(accepts = "include_groups", path = "bench/probe.cpp", text = source_file("bench/probe.cpp", "#include <vector>\n\n#include \"harness.h\"\n"),
        files = {"bench/harness.h": source_file("bench/harness.h", "int harness(void);\n")})
example(rejects = "include_groups", path = "c/@project_include_prefix@/probe.h",
        text = source_file("c/@project_include_prefix@/probe.h", "#include \"probe_internal.h\"\n"),
        files = {"c/@project_include_prefix@/probe_internal.h": source_file("c/@project_include_prefix@/probe_internal.h", "int probe_internal(void);\n")})


def _code_span_on_one_line(c):
    lines = c.lines()
    reports = []
    inside = False
    in_code = False
    for number in c.hit_lines(["comment", "code", "end", "close", "tick"]):
        line = lines[number - 1]
        if c.has("comment", number):
            inside = True
            in_code = False
        if inside and c.has("code", number):
            in_code = True
        if ((inside or re.match(r"\s*//", line)) and not in_code and c.has("tick", number) and line.count("`") % 2 == 1 and
            c.is_added(number)):
            reports.append("line %d: unbalanced backtick" % number)
        if inside and c.has("end", number):
            in_code = False
        if inside and c.has("close", number):
            inside = False
    return _denied(c, reports, "%s wraps a backtick code span across lines; re-flow so the span stays on one line:")

check("code_span_on_one_line", _code_span_on_one_line, paths = C_COMMENTED, view = "raw",
      patterns = dict(CODE_EDGES, comment = r"^\s*/\*", close = r"\*/", tick = "`"))

def _tags_separated_from_body(c):
    if not c.hits("tag"):
        return []
    lines = c.lines()
    # Each docblock runs from its opener to the first closer below it, as the opener line itself never closes one.
    spans = []
    opener = 0
    for number in c.hit_lines(["open", "close"]):
        if c.has("open", number):
            opener = opener or number
        elif opener:
            spans.extend(range(opener, number + 1))
            opener = 0
    if opener:
        spans.extend(range(opener, len(lines) + 1))
    reports = []
    in_code = False
    state = ""
    for number in spans:
        if c.has("open", number):
            state = "tag" if c.has("summary", number) else "start"
            continue
        if c.has("code", number):
            in_code = True
        if in_code:
            if c.has("end", number):
                in_code = False
            state = "body"
            continue
        if c.has("blank", number):
            state = "blank"
            continue
        if c.has("tag", number):
            if not c.has("heading", number) and state == "body" and c.is_added(number):
                reports.append("line %d: tag directly below a body paragraph" % number)
            state = "tag"
            continue
        if c.has("hanging", number):
            if state != "tag":
                state = "body"
            continue
        if c.has("prose", number):
            state = "body"
    return _denied(c, reports, "%s starts a tag section right below a body paragraph; put an empty comment line between:")

check("tags_separated_from_body", _tags_separated_from_body, paths = C_COMMENTED, view = "raw",
      patterns = dict(DOCBLOCK_EDGES, summary = "@(brief|param|tparam|return|note|sa|see)", code = r"^\s*\*\s*@(code|verbatim)",
                      end = "@end(code|verbatim)", blank = EMPTY_COMMENT_LINE, heading = "@(file|author|date|brief|copydoc|section)",
                      tag = r"^\s*\*\s+@(file|author|date|brief|param|tparam|return|returns|retval|note|warning|sa|see|throws|pre|post|" +
                            r"deprecated|copydoc|section)([^a-z]|$)",
                      hanging = r"^\s*\*\s{5,}[^\s]", prose = r"^\s*\*\s"))
example(rejects = "tags_separated_from_body", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Steals work from a neighbour.
 *
 *  Probing the neighbours in a coprime order keeps two drained threads apart.
 *  @sa probe_serial
 */
int probe(void);
"""))

def _tparams_separated_from_params(c):
    reports = []
    in_tparams = False
    previous = 0
    for number in c.hit_lines(["tparam", "param", "hanging"]):
        # Any other line ends the @tparam group.
        if number > previous + 1:
            in_tparams = False
        previous = number
        if c.has("tparam", number):
            in_tparams = True
            continue
        if in_tparams and c.has("param", number):
            if c.is_added(number):
                reports.append("line %d: @param directly after @tparam" % number)
            in_tparams = False
            continue
        if in_tparams and c.has("hanging", number):
            continue
        in_tparams = False
    return _denied(c, reports, "%s runs @param straight after @tparam; put an empty comment line between the groups:")

check("tparams_separated_from_params", _tparams_separated_from_params, paths = C_COMMENTED, view = "raw",
      patterns = {"tparam": r"^\s*\*\s+@tparam", "param": r"^\s*\*\s+@param", "hanging": r"^\s*\*\s{5,}[^\s]"})

def _declared_parameters(declaration):
    """The parameter names of the declaration a docblock precedes, in order, or none for a concept or a non-call."""
    declaration = re.sub(r"/\*[^*]*\*/", " ", declaration)
    declaration = re.sub("//[^\n]*", " ", declaration)
    if re.search(r"(^|[^A-Za-z0-9_])concept\s", declaration):
        return []
    declaration = re.sub("[{;].*$", "", declaration, 1)
    call = re.search(r"\(.*\)", declaration)
    if call == None:
        return []
    declaration = call.group(0)[1:-1]
    declaration = re.sub(r"\([^()]*\)", "", declaration)
    declaration = re.sub("<[^<>]*>", "", declaration)
    declaration = re.sub("<[^<>]*>", "", declaration)
    declaration = re.sub("=[^,]*", "", declaration)
    names = []
    for part in declaration.split(","):
        candidate = re.sub(r"\s*(\[[^\]]*\])?\s*$", "", part, 1)
        name = re.search("[A-Za-z_][A-Za-z0-9_]*$", candidate)
        if name == None:
            continue
        name = name.group(0)
        if name not in ["void", "const", "int", "float", "double", "char", "bool", "auto"] and name not in names:
            names.append(name)
    return names

def _misreferenced_parameters(c, block, declaration):
    """The report lines for parameters a docblock names without @p, on its added lines."""
    found = []
    names = _declared_parameters(declaration)
    in_code = False
    for entry in block:
        text = entry[1]
        if re.search("@(code|verbatim)", text):
            in_code = True
        if re.search("@end(code|verbatim)", text):
            in_code = False
            continue
        if in_code:
            continue
        text = re.sub(r"@(param|tparam)(\[[a-z,]+\])?\s+[A-Za-z_][A-Za-z0-9_]*", "", text, 1)
        text = re.sub(r"@b\s+\[[^\]]*\]", "", text)
        text = re.sub("<tt>[^\x01]*\x01", "", text.replace("</tt>", "\x01"))
        text = re.sub(r"@c\s+[^\s]+", "", text)
        for name in names:
            if ("`" + name + "`") in text and ("@p `" + name + "`") not in text:
                if c.is_added(entry[0]):
                    found.append("line %d: `%s` should read @p %s" % (entry[0], name, name))
            elif (re.search("[_0-9]", name) and re.search("(^|[^@A-Za-z0-9_`p ]|[^@] |^ )" + name + "([^A-Za-z0-9_`]|$)", text) and
                  not re.search("@p " + name + "([^A-Za-z0-9_]|$)", text)):
                if c.is_added(entry[0]):
                    found.append("line %d: bare %s should read @p %s" % (entry[0], name, name))
    return found

def _parameter_references_use_p(c):
    lines = c.lines()
    reports = []
    opener = 0
    for number in c.hit_lines(["open", "close"]):
        if c.has("open", number):
            opener = number
        if not opener or not c.has("close", number):
            continue
        block = [[line, lines[line - 1]] for line in range(opener, number + 1)]
        opener = 0
        if not any([c.is_added(entry[0]) for entry in block]):
            continue
        declaration = ""
        for line in range(number + 1, len(lines) + 1):
            if c.has("open", line) or c.has("blank", line) or c.has("directive", line):
                break
            declaration = declaration + " " + lines[line - 1]
            if c.has("statement", line) or len(declaration) > 2000:
                reports.extend(_misreferenced_parameters(c, block, declaration))
                break
    return _denied(c, reports, "%s names a parameter without @p; write @p name for the function's own parameters:")

check("parameter_references_use_p", _parameter_references_use_p, paths = C_COMMENTED, view = "raw", when = "always",
      patterns = {"open": r"^\s*/\*\*", "close": r"\*/", "blank": r"^\s*$", "directive": r"^\s*#", "statement": "[{;]"})


def _orphan_body(text):
    """The prose of a comment line without its marker and closer."""
    text = re.sub(r"^\s*(/\*\*?|\*|//[/!]?)\s?", "", text, 1)
    return re.sub(r"\s*\*/\s*$", "", text, 1)

def _no_orphan_last_line(c):
    lines = c.lines()
    reports = []
    state = {"continues": False, "comment": False, "body": "", "line": 0}

    def judge(number, is_comment, body, ends_paragraph, continuing):
        if state["continues"] and ends_paragraph and c.is_added(state["line"]):
            words = re.sub(r"^\s+", "", state["body"])
            if len(re.split(r"\s+", words)) <= 2 and len(words) < 20:
                reports.append("line %d: orphan `%s`" % (state["line"], words))
        state["continues"] = is_comment and state["comment"] and state["body"] != "" and body != "" and continuing
        state["comment"] = is_comment
        state["body"] = body
        state["line"] = number

    in_code = False
    previous = 0
    for number in c.hit_lines(["comment", "code", "end"]):
        # A line outside every comment ends the paragraph above it.
        if number > previous + 1:
            judge(previous + 1, False, "", True, False)
        previous = number
        line = lines[number - 1]
        is_comment = c.has("comment", number) and not c.has("closer", number)
        if c.has("code", number):
            in_code = True
        body = _orphan_body(line) if is_comment else ""
        inline_tag = re.match(r"\s*@(a|b|c|e|p|ref)\s", body) != None
        ends_paragraph = not is_comment or re.match(r"\s*$", body) != None or (re.match(r"\s*@", body) != None and not inline_tag) or "*/" in line
        continuing = (not in_code and not c.has("indented", number) and not re.search(r"[^\s]   *[^\s]", body) and
                      (not re.match(r"\s*(@|- |[0-9]+\. |\||[A-Z][A-Za-z]*( [A-Za-z]+)?( [A-Za-z]+)?: )", body) or inline_tag))
        judge(number, is_comment, body, ends_paragraph, continuing)
        if c.has("end", number):
            in_code = False
    if previous < len(lines):
        judge(previous + 1, False, "", True, False)
    return _denied(c, reports, "%s leaves an orphan of one or two words on a paragraph's last line; reword so it ends fuller:")

check("no_orphan_last_line", _no_orphan_last_line, paths = C_COMMENTED, view = "raw",
      patterns = dict(CODE_EDGES, comment = r"^\s*(\*|//)", closer = r"^\s*\*/", indented = r"^\s*//\s{4,}"))
example(rejects = "no_orphan_last_line", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief The standing instruction the store consults, plus the tally of calls that reached the
 *      store.
 *  @return The count.
 */
int probe(void);
"""))

ALL_CAPS_EMPHASIS = ("(^|[^A-Za-z_])(MUST|NEVER|ONLY|ALWAYS|EVERY|WHOLE|SHOULD|INVALIDAT[A-Z]*|ABOVE|AFTER|ALREADY|ALSO|BEFORE|" +
                     "BETWEEN|BLINDLY|BOTH|CONDITIONALLY|DELIBERATELY|DIFFERENT|EVEN|EXACTLY|EXCEPT|FRESH|HERE|HIGHEST|INSIDE|" +
                     "INVERTED|MOST|NARROWER|NEAREST|ONCE|ORIGINAL|OUTSIDE|REVERSED|SAME|SHORTER|TOTAL|UNSAFE|VALID|VISIBLE|" +
                     "WITHOUT)([^A-Za-z_]|$)")

check("comment_emphasis_lowercase", paths = C_COMMENTED, view = "raw", patterns = {"comment": COMMENT_LINE, "capitals": ALL_CAPS_EMPHASIS},
      message = "{path} uses ALL-CAPS emphasis in a comment; lowercase it and let the wording carry the weight:")
example(rejects = "comment_emphasis_lowercase", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** The comparator MUST be transparent. */
int probe(void);
"""))
example(rejects = "comment_emphasis_lowercase", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** The kernel reads BOTH halves of the row. */
int probe(void);
"""))

def _qualified_names_marked(c):
    lines = c.lines()
    reports = []
    inside = False
    in_code = False
    for number in c.hit_lines(["open", "code", "end", "close", "scope"]):
        line = lines[number - 1]
        if c.has("open", number):
            inside = True
            in_code = False
        if not inside:
            continue
        if c.has("code", number):
            in_code = True
        if not in_code and c.has("scope", number) and c.is_added(number):
            prose = re.sub("<tt>[^\x01]*\x01", "", line.replace("</tt>", "\x01"))
            prose = re.sub(r"@(c|p|ref|sa|see|copydoc|link)\s+[^\s]+", "", prose)
            prose = re.sub(r"https?:[^\s]+", "", prose)
            if re.search(r"(^|[^A-Za-z0-9_:@])[A-Za-z_][A-Za-z0-9_]*::[A-Za-z_~][A-Za-z0-9_:]*", prose):
                reports.append("line %d: %s" % (number, line))
        if c.has("end", number):
            in_code = False
        if c.has("close", number):
            inside = False
    return _denied(c, reports, "%s writes a qualified name bare in doc prose; mark it with @c or <tt>:")

check("qualified_names_marked", _qualified_names_marked, paths = C_COMMENTED, view = "raw",
      patterns = dict(DOCBLOCK_EDGES, scope = "::", **CODE_EDGES))
example(rejects = "qualified_names_marked", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Lookups are heterogeneous, just like std::map and std::set. */
int probe(void);
"""))

def _declaration_docs_not_line_comments(c):
    if not c.hit_lines("slashes"):
        return []
    reports = []
    in_comment = False
    pending = ""
    pending_line = 0
    kind = {}
    depth = 0
    statement = ""
    for number, text in enumerate(c.lines(), 1):
        line = text
        if in_comment:
            closing = line.find("*/")
            if closing < 0:
                continue
            line = line[closing + 2:]
            in_comment = False
        if "/*" in line:
            line = re.sub(r"/\*([^*]|\*[^/])*\*/", " ", line)
        opening = line.find("/*")
        if opening >= 0:
            line = line[:opening]
            in_comment = True
        comment_at = first_index(line, "//")
        code = line[:comment_at - 1] if comment_at else line
        blank = code.strip(" \t\n\r\f\v") == ""
        if comment_at and line[comment_at + 1:comment_at + 2] != "/" and blank:
            pending = text
            pending_line = number
        elif (kind.get(depth, "") == "record" and pending != "" and
              re.match(r"\s*[A-Za-z_][A-Za-z0-9_:<>,* ]* [A-Za-z_][A-Za-z0-9_]* *([={;]|$)", code)):
            if c.is_added(pending_line) or c.is_added(number):
                reports.append("line %d:%s" % (pending_line, pending))
            pending = ""
        elif not blank:
            pending = ""
        statement = statement + " " + code
        for found in re.findall("[{};]", code):
            if found == "{":
                depth += 1
                if kind.get(depth - 1, "") == "code":
                    kind[depth] = "code"
                elif re.search(RECORD_KEYWORD, statement):
                    kind[depth] = "record"
                elif re.search(NAMESPACE_KEYWORD, statement):
                    kind[depth] = "namespace"
                else:
                    kind[depth] = "code"
            elif found == "}" and depth > 0:
                kind.pop(depth, None)
                depth -= 1
            statement = ""
    return _denied(c, reports, "%s documents a declaration with a bare `//` comment;\n" +
                               "            use a /** ... */ block, and keep `//` for notes inside bodies:")

check("declaration_docs_not_line_comments", _declaration_docs_not_line_comments, paths = C_COMMENTED, view = "raw", when = "always",
      patterns = {"slashes": "//"})
example(rejects = "declaration_docs_not_line_comments", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""struct probe_t {
    // The value.
    int value;
};
"""))
example(accepts = "declaration_docs_not_line_comments", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""static inline int probe(void) {
    // A local, where `//` is an implementation note.
    int value = 0;
    return value;
}
"""))

# endregion Doxygen Blocks

# region Binding Docs

BINDING_SOURCES = ["*.rs", "*.go", "*.swift", "*.zig", "*.mojo", "*.ts", "*.mts", "*.js", "*.mjs", "*.cjs", "*.py", "*.pyi", "python/*.c"]
TYPESCRIPT_SOURCES = ["*.ts", "*.mts", "*.js", "*.mjs", "*.cjs"]
CAPITALIZED_EMPHASIS = r"(^|[^A-Za-z_])(ONLY|NEVER|ALWAYS|EVERY|WHOLE|MUST|NOT)([^A-Za-z_]|$)"

def _characters(text):
    """The width of a line in characters, a trailing paragraph tab and UTF-8 continuation bytes uncounted."""
    return len(re.sub("[\x80-\xbf]", "", re.sub(r"\t$", "", text, 1)))

def _is_python_glue(path):
    return path.startswith("python/") and path.endswith(".c")

def _binding_comment_marker(path):
    """The comment marker whose text is prose, anchored at line start, per binding language."""
    if path.endswith(".rs") or path.endswith(".zig"):
        return r"^\s*//[/!]?"
    if path.endswith(".go"):
        return r"^\s*//"
    if path.endswith(".swift"):
        return r"^\s*///?"
    if any([path.endswith(extension) for extension in [".ts", ".mts", ".js", ".mjs", ".cjs"]]):
        return r"^\s*(/\*\*|\*|//)"
    if path.endswith(".py") or path.endswith(".pyi") or path.endswith(".mojo") or _is_python_glue(path):
        return r"^\s*#"
    return None

def _staged_file_lines(c):
    """The staged file's lines with trailing empty lines dropped, as `$(< file)` leaves them."""
    lines = c.lines()
    end = len(lines)
    for _ in range(len(lines)):
        if end == 0 or lines[end - 1] != "":
            break
        end -= 1
    if end == 0:
        return [""]
    return lines[:end]

def _binding_prose_lines(c):
    """The lines whose comments the binding checks read: the file itself, or for the CPython glue one `# `-prefixed
    line per `doc_*[]` literal line, empty elsewhere, so line numbers still match the file. With
    `go_doc_fences_are_code`, a Go `//` line indented by a tab is code and reads as an empty line."""
    if c.path().endswith(".go") and c.setting("go_doc_fences_are_code"):
        return ["" if re.match("\\s*//\t", line) else line for line in c.lines()]
    if not _is_python_glue(c.path()):
        return c.lines()
    prose = []
    inside = False
    for line in _staged_file_lines(c):
        if re.match(r"\s*(static\s+)?char const doc_[A-Za-z0-9_]*\[\]\s*=", line):
            inside = True
            prose.append("")
            continue
        if not inside:
            prose.append("")
            continue
        literal = re.search(r'"([^"\\]|\\.)*"', line)
        if literal:
            text = literal.group(0)[1:-1]
            paragraph_end = re.search(r"\\n\\n$", text) != None
            text = re.sub(r"(\\n)+$", "", text, 1).replace('\\"', '"').replace("\\\\", "\\")
            prose.append("# " + text + ("\t" if paragraph_end else ""))
        else:
            prose.append("")
        if re.search(r";\s*(//.*)?$", line):
            inside = False
    return prose

def _binding_scan(c):
    """One record per binding prose line: its number and text, whether it is a comment, its body, and its fence state."""
    marker = _binding_comment_marker(c.path())
    if marker == None:
        return []
    records = []
    in_fence = False
    for index, text in enumerate(_binding_prose_lines(c)):
        opener = re.match(marker, text)
        commented = opener != None and re.match(r"\s*\*/", text) == None
        body = ""
        if commented:
            body = re.sub(r"^\s", "", text[len(opener.group(0)):], 1)
        fence_edge = False
        if commented and re.match(r"\s*```", body):
            in_fence = not in_fence
            fence_edge = True
        if not commented:
            in_fence = False
        records.append({"line": index + 1, "text": text, "commented": commented, "body": body,
                        "in_fence": in_fence, "fence_edge": fence_edge})
    return records

def _is_prose(record):
    return record["commented"] and not record["in_fence"] and not record["fence_edge"]

def _binding_fences_name_language(c):
    bare = ["line %d: %s" % (record["line"], record["text"]) for record in _binding_scan(c)
            if record["fence_edge"] and record["in_fence"] and c.is_added(record["line"]) and
               re.match(r"\s*```\s*$", record["body"])]
    if not bare:
        return []
    return [c.deny(bare, "%s opens a code fence without naming its language; write ```sh, ```js, ```text and so on:" % c.path())]

check("binding_fences_name_language", _binding_fences_name_language, paths = BINDING_SOURCES, exclude = ["*.rs"], view = "raw",
      patterns = {"fence": "```"})
example(rejects = "binding_fences_name_language", path = "javascript/probe.ts", text = source_file("javascript/probe.ts", r"""/**
 *  Builds the probe:
 *
 *  ```
 *  npm run build
 *  ```
 */
export function probe() {}
"""))
example(accepts = "binding_fences_name_language", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""/// Probes once:
///
/// ```
/// probe();
/// ```
pub fn probe() {}
"""))
example(accepts = "binding_fences_name_language", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""/// Builds the probe in release mode:
///
/// ```sh
/// cargo build --release
/// ```
pub fn probe() {}
"""))
example(accepts = "binding_fences_name_language", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""/// Merges two accumulators with `fn(T, T) -> T`.
pub fn probe() {}
"""))

def _binding_prose_width(c):
    wide = ["line %d: %d columns" % (record["line"], _characters(record["text"])) for record in _binding_scan(c)
            if _is_prose(record) and c.is_added(record["line"]) and not re.search(r"https?://", record["text"]) and
               _characters(record["text"]) > 100]
    if not wide:
        return []
    return [c.deny(wide, "%s writes a doc or comment line past 100 columns; rewrite the sentence to fit:" % c.path())]

check("binding_prose_width", _binding_prose_width, paths = BINDING_SOURCES, view = "raw", patterns = {"wide": ".{101}"})
example(rejects = "binding_prose_width", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""/// Computes the probe over every row of the input, which keeps going well past the prose width here.
pub fn probe() {}
"""))

def _binding_prose_filled(c):
    reports = []
    held = []
    previous_flowing = False
    previous_marker = ""
    in_metadata = False
    for record in _binding_scan(c):
        body = record["body"]
        # A PEP 723 `# /// script` block holds TOML, not prose, up to its closing `# ///`.
        if c.path().endswith(".py") and record["commented"] and (body.rstrip() == "/// script" or in_metadata):
            in_metadata = body.rstrip() != "///"
            reports.extend(paragraph_room(c, held, _characters))
            held = []
            previous_flowing = False
            continue
        in_metadata = False
        note_marker = ""
        note = re.match(r"[?!]\s+", body)
        if note:
            note_marker = body[0]
            body = body[len(note.group(0)):]
        starts_entry = re.match(r"([-*+] |[0-9]+\. |@|#|\||[A-Z][A-Za-z]*( [A-Za-z]+)?( [A-Za-z]+)?: )", body) != None or note_marker != previous_marker
        flowing = (_is_prose(record) and body != "" and not re.search(r"[^\s]   *[^\s]", body) and
                   not re.search(r"https?://", body) and not re.match(r"\s", body) and
                   not re.match(r"[A-Za-z0-9_.-]+/[^\s]*$", body) and
                   not re.match(r"(swift-tools-version|go:|\+build|@ts-|eslint|nolint|noqa|type: ?ignore|region |endregion|MARK:|-\*-)", body))
        if not (flowing and not starts_entry and previous_flowing):
            reports.extend(paragraph_room(c, held, _characters))
            held = []
        if flowing:
            held.append([record["line"], body, _characters(record["text"])])
        previous_flowing = (flowing and not re.search(r":\s*(\*/)?\s*$", body) and not body.startswith("#") and
                            not record["text"].endswith("\t"))
        previous_marker = note_marker
    reports.extend(paragraph_room(c, held, _characters))
    if not reports:
        return []
    return [c.deny(reports, "%s leaves a doc or comment line underfilled; it breaks a sentence while the next word\n" % c.path() +
                            "            fits under the paragraph's widest line, so pull the word up or re-flow:")]

check("binding_prose_filled", _binding_prose_filled, paths = BINDING_SOURCES, view = "raw")
example(accepts = "binding_prose_filled", path = "python/probe.py", text = source_file("python/probe.py", r"""# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""))
example(rejects = "binding_prose_filled", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""// /// Probes
/// Computes the probe over every row of the input, accumulating in f64 so the long rows stay exact,
/// and writes
/// one value per row back into the output.
pub fn probe() {}
"""))
example(rejects = "binding_prose_filled", path = "python/probe.py", text = source_file("python/probe.py", r"""# /// script
# requires-python = ">=3.12"
# ///
# Computes the probe over every row of the input, accumulating in f64 so the long rows stay exact,
# and writes
# one value per row back into the output.
"""))
example(rejects = "binding_prose_filled", path = "python/probe.py", text = source_file("python/probe.py", r"""# /// script
# requires-python = ">=3.12"
# ///  
# Computes the probe over every row of the input, accumulating in f64 so the long rows stay exact,
# and writes
# one value per row back into the output.
"""), also = ["ruff_format_on_added_lines"])
example(rejects = "binding_prose_filled", path = "python/probe.py", text = source_file("python/probe.py", r"""# /// script

ROWS = 1
# Computes the probe over every row of the input, accumulating in f64 so the long rows stay exact,
# and writes
# one value per row back into the output.
"""))
example(rejects = "binding_prose_filled", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""/// Computes the probe over every row of the input, accumulating in f64 so the long rows stay exact,
/// and writes
/// one value per row back into the output.
pub fn probe() {}
"""))
example(accepts = "binding_prose_filled", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""/// Computes the probe over every row of the input, accumulating in f64 so that the long rows stay
/// exact, and writes one value per row back into the output.
///
/// # Arguments
/// - `rows` - Row-major input of shape __[rows,columns]__, which the kernel reads once per call
///   and never writes.
pub fn probe() {}
"""))
example(accepts = "binding_prose_filled", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""/// Computes the probe over every row of the input, accumulating in f64 so that the long rows stay
/// exact, and writes one value per row back into the output.
pub fn probe() {
    // ? The rows arrive in order.
    // ! Never reorder them.
}
"""))

def _binding_prose_without_asides(c):
    asides = []
    for record in _binding_scan(c):
        if not (_is_prose(record) and c.is_added(record["line"])):
            continue
        prose = re.sub(r"\[[^\]]*\]\([^)]*\)", "", re.sub("`[^`]*`", "", record["body"]))
        for _ in range(len(prose) + 1):
            found = re.search(r"(^|\s)\([A-Za-z][^()]*\)", prose)
            if not found:
                break
            aside = found.group(0)
            prose = prose[found.end():]
            if not re.search(r"[=+*/<>^%]|×|·|−|≤|≥|\(s\)$|^\s*\([a-z_]+(, ?[a-z_]+)+\)$", aside) and not prose.startswith(":"):
                asides.append("line %d: %s" % (record["line"], aside))
                break
    if not asides:
        return []
    return [c.deny(asides, "%s puts a parenthetical aside in doc prose; rework it into a comma, an em-dash,\n" % c.path() +
                           "            or a second sentence:")]

check("binding_prose_without_asides", _binding_prose_without_asides, paths = BINDING_SOURCES, view = "raw",
      patterns = {"aside": r"\([A-Za-z]"})
example(rejects = "binding_prose_without_asides", path = "golang/probe.go", text = source_file("golang/probe.go", r"""package bindings

// Probe returns the great-circle distance (in meters).
func Probe() {}
"""))
example(rejects = "binding_prose_without_asides", path = "golang/probe.go", text = source_file("golang/probe.go", r"""package bindings

// Probe returns the distance (great-circle — never Euclidean) between the two points.
func Probe() {}
"""))
example(accepts = "binding_prose_without_asides", path = "golang/probe.go", text = source_file("golang/probe.go", r"""package bindings

// Probe returns 1 - (a / b) and calls [Matrix.Depth] once, like `probe(a, b)` does.
func Probe() {}
"""))

def _binding_formula_not_in_backticks(c):
    formulas = ["line %d: %s" % (record["line"], record["body"]) for record in _binding_scan(c)
                if record["commented"] and not record["in_fence"] and c.is_added(record["line"]) and
                   (re.search(r"`[^`]*([^\s^]\^([0-9(]|T[^A-Za-z0-9_])|sqrt\(|\|\|[^|`]+\|\|)[^`]*`", record["body"]) or
                    re.search(r"`\[[^\]`]*\*[^\]`]*\]`", record["body"]))]
    if not formulas:
        return []
    return [c.deny(formulas, "%s puts a formula in a code span; write it as plain Unicode prose, as in aᵀ × M × b:" % c.path())]

check("binding_formula_not_in_backticks", _binding_formula_not_in_backticks, paths = BINDING_SOURCES, view = "raw",
      patterns = {"tick": "`"})
example(rejects = "binding_formula_not_in_backticks", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""/// Normalizes as `y = x * rsqrt(mean(x^2) + eps)`.
pub fn probe() {}
"""))
example(accepts = "binding_formula_not_in_backticks", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""/// Normalizes as y = x / √(mean(x²) + ε), writing `height * width` values.
pub fn probe() {}
"""))

SHAPE_DIMENSION = "([mnk]|rows|cols|columns|height|width|depth|count)"

def _binding_shapes_bracketed(c):
    shapes = []
    for record in _binding_scan(c):
        if not (record["commented"] and not record["in_fence"] and c.is_added(record["line"])):
            continue
        prose = re.sub("`[^`]*`", "", record["body"])
        if (re.search("(^|[^A-Za-z_])" + SHAPE_DIMENSION + " ?× ?" + SHAPE_DIMENSION + "([^A-Za-z_]|$)", prose) or
            re.search("(^|[^A-Za-z_])" + SHAPE_DIMENSION + " x " + SHAPE_DIMENSION + "([^A-Za-z_]|$)", prose) or
            re.search(r"shape[^.]{0,16}\([a-z_]+, ?[a-z_]+(, ?[a-z_]+)*\)", prose)):
            shapes.append("line %d: %s" % (record["line"], record["body"]))
    if not shapes:
        return []
    return [c.deny(shapes, "%s spells a shape as a product or a tuple; write [rows,columns]:" % c.path())]

check("binding_shapes_bracketed", _binding_shapes_bracketed, paths = BINDING_SOURCES, view = "raw",
      patterns = {"shape": "×| x |shape"})
example(rejects = "binding_shapes_bracketed", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""/// Returns the product matrix C of m × n entries.
pub fn probe() {}
"""))
example(rejects = "binding_shapes_bracketed", path = "python/probe.c", text = source_file("python/probe.c", r"""char const doc_probe[] =                                              //
    "Probe a value.\n\n"                                              //
    "Args:\n"                                                         //
    "    a (Tensor): Matrix with shape (height, depth).\n";
"""))

def _binding_continuation_indent(c):
    ragged = []
    anchor = 0
    for record in _binding_scan(c):
        body = record["body"]
        if not _is_prose(record) or re.match(r"\s*$", body):
            anchor = 0
        elif re.match(r"@(param|returns|throws|remarks|typeParam|deprecated)\s", body):
            anchor = 5
        elif re.match(r" *([-*+]|[0-9]+\.) ", body):
            anchor = len(re.match(r" *([-*+]|[0-9]+\.) +", body).group(0)) + 1
        elif re.match("[@#]", body):
            anchor = 0
        elif anchor and c.is_added(record["line"]):
            column = len(re.match(" *", body).group(0)) + 1
            if column != anchor:
                ragged.append("line %d: continuation at column %d of the doc text, expected %d" % (record["line"], column, anchor))
    if not ragged:
        return []
    return [c.deny(ragged, "%s misaligns a doc continuation; a TSDoc tag hangs 4 past its @, and a bullet, Swift's\n" % c.path() +
                           "            - Parameter: and - Note: included, aligns its continuation under the bullet text:")]

check("binding_continuation_indent", _binding_continuation_indent, paths = ["*.swift", "*.rs"] + TYPESCRIPT_SOURCES, view = "raw")
example(rejects = "binding_continuation_indent", path = "swift/Probe.swift", text = source_file("swift/Probe.swift", r"""public struct Probe {
    /// - Warning: This may move storage, which invalidates every `view()`, `span()` and `row()`
    ///     pointer obtained before the call.
    public func reserve() {}
}
"""))

def _binding_tag_entries_span_at_most_three_lines(c):
    sprawling = []
    entry = 0
    span = 0
    touched = False
    for record in _binding_scan(c) + [None]:
        body = "" if record == None else record["body"]
        if record != None and _is_prose(record) and not re.match(r"\s*$", body):
            if (re.match(r"- (Parameter|Parameters|Returns|Throws|Warning|Note|Important|Precondition|Postcondition|Complexity|Attention)[ :]", body) or
                re.match(r"@(param|returns|throws|remarks|typeParam|deprecated)\s", body) or
                re.match(r"    [A-Za-z_][A-Za-z0-9_]* \([^)]*\): ", body)):
                if entry and span > 3 and touched:
                    sprawling.append("line %d: entry runs %d lines" % (entry, span))
                entry = record["line"]
                span = 1
                touched = c.is_added(record["line"])
                continue
            if entry and re.match(r"\s\s+[^\s]", body) and not re.match(r"    [A-Za-z_][A-Za-z0-9_]* \(", body):
                span += 1
                if c.is_added(record["line"]):
                    touched = True
                continue
        if entry and span > 3 and touched:
            sprawling.append("line %d: entry runs %d lines" % (entry, span))
        entry = 0
    if not sprawling:
        return []
    return [c.deny(sprawling, "%s lets a doc entry run past three lines; keep it short and move the rest into the body:" % c.path())]

check("binding_tag_entries_span_at_most_three_lines", _binding_tag_entries_span_at_most_three_lines, paths = BINDING_SOURCES, view = "raw")

def _binding_markdown_underscored(c):
    asterisks = []
    for record in _binding_scan(c):
        if not (_is_prose(record) and c.is_added(record["line"])):
            continue
        prose = re.sub("`[^`]*`", "", record["body"])
        if re.search(r"\*\*[^*\s][^*]*\*\*", prose):
            asterisks.append("line %d: **strong** reads __strong__" % record["line"])
        elif re.search(r"(^|[^*A-Za-z0-9_])\*[^*\s][^*]*[^*\s\\]\*([^*A-Za-z0-9_]|$)", prose):
            asterisks.append("line %d: *emphasis* reads _emphasis_" % record["line"])
        elif re.match(r"\s*\* ", prose):
            asterisks.append("line %d: * bullet reads - bullet" % record["line"])
    if not asterisks:
        return []
    return [c.deny(asterisks, "%s marks Markdown with asterisks; write __strong__, _emphasis_ and - bullets:" % c.path())]

check("binding_markdown_underscored", _binding_markdown_underscored, paths = ["*.rs", "*.swift"] + TYPESCRIPT_SOURCES, view = "raw",
      patterns = {"asterisk": r"\*"})
example(rejects = "binding_markdown_underscored", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""/// Takes the closure **by value** and joins internally.
pub fn probe() {}
"""))
example(rejects = "binding_markdown_underscored", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""/// Probes the value.
///
/// * `value` - The value.
pub fn probe() {}
"""))
example(accepts = "binding_markdown_underscored", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""/// Takes the closure __by value__, _not_ by reference, and returns `a * b * c`, which is a * b.
///
/// - `value` - The value.
pub fn probe() {}
"""))

def _binding_emphasis_lowercase(c):
    if c.path().endswith(".py") or c.path().endswith(".pyi"):
        capitals = [line for line in added_hit_lines(c, ["capitals"]) if re.search(CAPITALIZED_EMPHASIS, c.lines()[line - 1])]
    else:
        capitals = ["line %d: %s" % (record["line"], record["body"]) for record in _binding_scan(c)
                    if record["commented"] and not record["in_fence"] and c.is_added(record["line"]) and
                       re.search(BINDING_CAPITALS, record["body"])]
    if not capitals:
        return []
    return [c.deny(capitals, "%s uses ALL-CAPS emphasis in a doc; lowercase it and let the wording carry the weight:" % c.path())]

BINDING_CAPITALS = r"(^|[^A-Za-z_])(ONLY|NEVER|ALWAYS|EVERY|WHOLE|INVALIDAT[A-Z]*|MUST|NOT)([^A-Za-z_]|$)"

check("binding_emphasis_lowercase", _binding_emphasis_lowercase, paths = BINDING_SOURCES, view = "raw",
      patterns = {"capitals": BINDING_CAPITALS})
example(rejects = "binding_emphasis_lowercase", path = "python/probe.py", text = source_file("python/probe.py", "\"\"\"Reads ONLY the header.\"\"\"\n"))
example(accepts = "binding_emphasis_lowercase", path = "python/probe.py", text = source_file("python/probe.py", "\"\"\"Reads only the header.\"\"\"\n"))
example(rejects = "binding_emphasis_lowercase", path = "swift/Probe.swift", text = source_file("swift/Probe.swift", r"""/// Reserving storage is NEVER free.
public func reserve() {}
"""))

def _python_docstring_sections(c):
    sections = ["%d:%s" % (index + 1, line) for index, line in enumerate(_binding_prose_lines(c))
                if re.search(r"^# (Parameters|Arguments|Return|Raise):$", line)]
    if not sections:
        return []
    return [c.deny(sections, "%s names a docstring section outside Google style; use Args:, Returns:, Raises:" % c.path())]

check("python_docstring_sections", _python_docstring_sections, paths = ["python/*.c"], view = "raw")
example(rejects = "python_docstring_sections", path = "python/probe.c", text = source_file("python/probe.c", r"""char const doc_probe[] =                                              //
    "Probe a value.\n\n"                                              //
    "Parameters:\n"                                                   //
    "    value (int): The value.\n";
"""))

def _go_package_comment_in_package_file(c):
    file = c.path().rpartition("/")[2]
    comment = 0
    for index, line in enumerate(_staged_file_lines(c)):
        if line.startswith("//"):
            comment = index + 1
            continue
        if line.startswith("package "):
            fields = line.split()
            package = fields[1] if len(fields) > 1 else ""
            if comment and comment == index and file != package + ".go":
                return [c.deny(["line %d: package comment outside %s.go" % (index + 1, package)],
                               "%s documents the package outside the file named after it; move the package comment there:" % c.path())]
            return []
        comment = 0
    return []

GO_AUTHOR = r"^// Author: [A-Z][^.]*$"
GO_DATE = r"^// Date: [A-Z][a-z]+ [0-9]+, [0-9][0-9][0-9][0-9]$"

def _go_file_header(c):
    lines = _staged_file_lines(c)
    path = c.path()

    def line_at(number):
        return lines[number - 1] if number >= 1 and number <= len(lines) else ""

    package_line = 0
    for index, line in enumerate(lines):
        if line.startswith("package "):
            package_line = index + 1
            break
    header = None
    if package_line > 1 and line_at(package_line - 1).startswith("//"):
        if (line_at(package_line - 3) != "// File: " + path or not re.search(GO_AUTHOR, line_at(package_line - 2)) or
            not re.search(GO_DATE, line_at(package_line - 1)) or line_at(package_line - 4) != "//"):
            header = "line %d: the package comment must end with //, // File: %s, // Author: <author>, // Date: <date>" % (package_line, path)
    else:
        first = 3 if re.match("// [^ ]", line_at(1)) and line_at(2) == "//" else 1
        if (line_at(first) != "// File: " + path or not re.search(GO_AUTHOR, line_at(first + 1)) or
            not re.search(GO_DATE, line_at(first + 2)) or line_at(first + 3) != ""):
            header = "line 1: the file must open with an optional summary and //, then // File: %s, // Author: <author>, // Date: <date>, an empty line" % path
    if header == None:
        return []
    return [c.deny([header], "%s opens without its file header, the // File:, // Author: and // Date: fields:" % c.path())]

def _rust_module_fields(c):
    path = c.path()
    documented = False
    last = ""
    before_last = ""
    third_last = ""
    for index, line in enumerate(_staged_file_lines(c)):
        if not documented and line.startswith("#!["):
            continue
        fields = None
        if not documented and not line.startswith("//!"):
            fields = "line %d: no //! module doc" % (index + 1)
        elif line.startswith("//!"):
            documented = True
            third_last = before_last
            before_last = last
            last = line
            continue
        elif third_last != "//! File: " + path:
            fields = "module doc must end with //! File: " + path
        elif not re.match("//! Author: [A-Z]", before_last):
            fields = "module doc must follow //! File: with //! Author: <author>"
        elif not re.match(r"//! Date: [A-Z][a-z]+ [0-9]+, [0-9][0-9][0-9][0-9]$", last):
            fields = "module doc must end with //! Date: <Month D, YYYY>"
        if fields == None:
            return []
        return [c.deny([fields], "%s opens without the module fields; end its //! doc with File:, Author: and Date: lines:" % path)]
    return []

def _bracket_balance(line):
    """How many more brackets the line opens than it closes, outside its quoted strings and its comment."""
    line = re.sub(r"#.*", "", re.sub("\"[^\"]*\"|'[^']*'", "", line), 1)
    return len(re.findall(r"[(\[{]", line)) - len(re.findall(r"[\])}]", line))

def _python_attributes_use_docstrings(c):
    name = c.path().rpartition("/")[2]
    if name.startswith(".") or name == "example.py" or name == "setup.py":
        return []
    commented = []
    inside_string = False
    comment_line = 0
    is_directive = False
    scope_indents = []
    scope_kinds = []
    bracket_depth = 0
    for index, line in enumerate(c.lines()):
        number = index + 1
        if line.count('"""') % 2 == 1:
            inside_string = not inside_string
            continue
        if inside_string or re.match(r"\s*$", line):
            continue
        if re.match(r"\s*#", line):
            comment_line = number
            is_directive = re.match(r"\s*#\s*(region|endregion|noqa|type:|fmt:|pragma|pyright:|ruff:|mypy:|isort:)", line) != None
            continue
        depth = len(re.match(r"\s*", line).group(0))
        if bracket_depth == 0:
            for _ in range(len(scope_indents)):
                if scope_indents[-1] < depth:
                    break
                scope_indents.pop()
                scope_kinds.pop()
            at_attribute_scope = not scope_kinds or scope_kinds[-1] == "class"
            if (at_attribute_scope and comment_line == number - 1 and not is_directive and
                re.match(r"\s*[A-Za-z_][A-Za-z0-9_]*\s*(:[^=]+)?=[^=]", line) and (c.is_added(comment_line) or c.is_added(number))):
                commented.append("line %d: %s" % (number, line))
            if re.match(r"\s*class\s", line):
                scope_indents.append(depth)
                scope_kinds.append("class")
            elif re.match(r"\s*(async\s+)?def\s", line):
                scope_indents.append(depth)
                scope_kinds.append("def")
        bracket_depth += _bracket_balance(line)
        if bracket_depth < 0:
            bracket_depth = 0
    if not commented:
        return []
    return [c.deny(commented, "%s documents an attribute with a # comment above it; write a docstring below it instead:" % c.path())]

def _python_module_fields(c):
    path = c.path()
    if path.rpartition("/")[2].startswith("."):
        return []
    opened = False
    closed = False
    text = ""
    fields = None
    for index, line in enumerate(_staged_file_lines(c)):
        if index == 0 and line.startswith("#!"):
            continue
        if not opened and re.match(r"\s*$", line):
            continue
        if not opened:
            if not line.startswith('"""'):
                fields = "line %d: no module docstring" % (index + 1)
                break
            opened = True
            text = line
            if re.match(r'""".*"""$', line) and len(line) > 6:
                closed = True
            else:
                continue
        elif not closed:
            text = text + "\n" + line
            if '"""' in line:
                closed = True
            else:
                continue
        if not re.search("\nFile: " + path + "\n", text):
            fields = "docstring lacks File: " + path
        elif not re.search("\nAuthor: [A-Z][^\n]*\n", text):
            fields = "docstring lacks Author:"
        elif not re.search("\nDate: [A-Z][a-z]+ [0-9]+, [0-9][0-9][0-9][0-9]\n", text):
            fields = "docstring lacks Date: Month D, YYYY"
        break
    if fields == None:
        return []
    return [c.deny([fields], "%s opens without the module fields; end its docstring with File:, Author: and Date: lines:" % path)]

def _tsdoc_continuation_two_spaces(c):
    narrow = []
    inside = False
    for index, line in enumerate(c.lines()):
        if is_docblock_opener(line):
            inside = True
        if inside and c.is_added(index + 1) and re.match(r"\s*\* [^\s]", line) and not re.match(r"\s*\* /", line):
            narrow.append("line %d:%s" % (index + 1, line))
        if "*/" in line:
            inside = False
    if not narrow:
        return []
    return [c.deny(narrow, "%s indents a docblock line by one space after its *; use two, as the C headers do:" % c.path())]

def _tsdoc_file_header(c):
    path = c.path()
    shebang_lines = 0
    header = None
    for index, line in enumerate(_staged_file_lines(c)):
        number = index + 1
        if number == 1 and line.startswith("#!"):
            shebang_lines = 1
            continue
        header_line = number - shebang_lines
        if header_line == 1 and line != "/**":
            header = "line %d: header must open with /**" % number
        elif header_line == 2 and line != " *  @file " + path:
            header = "line %d: header must read *  @file %s" % (number, path)
        elif header_line == 3 and not re.match(r" \*  @author [A-Z]", line):
            header = "line %d: @author expected" % number
        elif header_line == 4 and not re.match(r" \*  @date [A-Z][a-z]+ [0-9]+, [0-9][0-9][0-9][0-9]$", line):
            header = "line %d: @date Month D, YYYY expected" % number
        elif header_line == 5:
            if not re.match(r" \*  @brief [A-Z]", line):
                header = "line %d: @brief expected" % number
            break
        if header != None:
            break
    if header == None:
        return []
    return [c.deny([header], "%s opens without its header: @file <path>, @author, @date, @brief:" % path)]

def _tsdoc_brief_only_in_header(c):
    briefs = []
    header_closed = False
    for index, line in enumerate(c.lines()):
        if "*/" in line and not header_closed:
            header_closed = True
            continue
        if header_closed and c.is_added(index + 1) and re.match(r"\s*\*\s*@brief", line):
            briefs.append("line %d:%s" % (index + 1, line))
    if not briefs:
        return []
    return [c.deny(briefs, "%s uses @brief below the file header; let the first sentence be the summary:" % c.path())]

def _tsdoc_above_declarations(c):
    line_comments = []
    comment_line = 0
    comment = ""
    for index, line in enumerate(c.lines()):
        number = index + 1
        if re.match("//[^/]", line) or line == "//":
            comment_line = number
            comment = line
            continue
        if (comment_line == number - 1 and
            re.match(r"(export\s+)?(default\s+)?(declare\s+)?(abstract\s+)?(async\s+)?(function|class|enum|interface|type|const|let|var)\s", line) and
            (c.is_added(comment_line) or c.is_added(number))):
            line_comments.append("line %d:%s" % (comment_line, comment))
        comment_line = 0
    if not line_comments:
        return []
    return [c.deny(line_comments, "%s documents a declaration with a bare `//` comment; use a /** ... */ TSDoc block:" % c.path())]

# The JSDoc tag check as data, for a project to register over narrower paths.
TSDOC_TAG_SYNTAX = {
    "patterns": {"docblock": DOCBLOCK_LINE, "jsdoc": r"@(param|returns?)\s+\{|@param\s+[A-Za-z0-9_]+\s+[^-]"},
    "message": "{path} uses JSDoc tag syntax;\n" + "            write `@param name - text` and `@returns text`, without {type} braces:",
}

check("rust_module_fields", _rust_module_fields, paths = ["*.rs"], view = "raw")
example(rejects = "rust_module_fields", path = "rust/probe.rs", text = r"""//! Probes a value.
pub fn probe() {}
""")
check("go_doc_headings_hash_prefixed", paths = ["*.go"], view = "raw", patterns = {"heading": r"^\s*// [A-Z][A-Za-z ]*:$"},
      message = "{path} uses a Go pseudo-heading ending in a colon;\n" +
                "            write a doc heading as `// # Title` with blank comment lines around it:")
example(rejects = "go_doc_headings_hash_prefixed", path = "golang/probe.go", text = source_file("golang/probe.go", r"""package probe

// Usage:
func Probe() {}
"""))
check("go_doc_links_bracketed", paths = ["*.go"], view = "raw",
      patterns = {"comment": r"^\s*//", "call": r"(^|[^A-Za-z0-9_.\[])[A-Z][A-Za-z0-9_]*[a-z][A-Za-z0-9_]*\("},
      message = "{path} references an exported Go name as a call;\n" + "            link it as [Name] or [Type.Method] instead:")
example(rejects = "go_doc_links_bracketed", path = "golang/probe.go", text = source_file("golang/probe.go", r"""package probe

// Calls Probe() once.
func Probe() {}
"""))
example(accepts = "go_doc_links_bracketed", path = "golang/probe.go", text = source_file("golang/probe.go", r"""package probe

// Calls [Probe] once.
func Probe() {}
"""))
check("go_method_links_bracketed", paths = ["*.go"], view = "raw", unless = ["code"],
      patterns = {"comment": r"^\s*//", "code": "^\\s*//\t", "call": r"[A-Za-z_]+\.[A-Z][A-Za-z0-9_]*\(\)"},
      message = "{path} references a Go method as a call; link it as [Type.Method]:")
example(rejects = "go_method_links_bracketed", path = "golang/probe.go", text = source_file("golang/probe.go", r"""package bindings

// Probe reads b.Depth() dimensions per row.
func Probe() {}
"""))
check("go_package_comment_in_package_file", _go_package_comment_in_package_file, paths = ["*.go"], view = "raw")
example(rejects = "go_package_comment_in_package_file", path = "golang/probe.go", text = r"""// Package bindings wraps the library.
//
// File: golang/probe.go
// Author: Selftest
// Date: January 1, 2026
package bindings
""")
example(accepts = "go_package_comment_in_package_file", path = "golang/bindings.go", text = r"""// Package bindings wraps the library for Go, one batch call per kernel family.
//
// File: golang/bindings.go
// Author: Selftest
// Date: January 1, 2026
package bindings
""")
check("go_file_header", _go_file_header, paths = ["*.go"], view = "raw")
example(rejects = "go_file_header", path = "golang/bindings.go", text = r"""// Package bindings wraps the library for Go, one batch call per kernel family.
package bindings
""")
example(rejects = "go_file_header", path = "golang/probe.go", text = r"""package probe
""")
example(accepts = "go_file_header", path = "golang/probe.go", text = r"""// Probes a value over Go strings.
//
// File: golang/probe.go
// Author: Selftest
// Date: January 1, 2026

package probe
""")
check("tsdoc_file_header", _tsdoc_file_header, paths = ["*.swift"] + TYPESCRIPT_SOURCES, exclude = ["Package.swift", "*/Package.swift"], view = "raw")
example(rejects = "tsdoc_file_header", path = "swift/Probe.swift", text = r"""//
//  swift/Probe.swift
//  One staged fixture for one rule.
//
//  - Author: Selftest
//  - Date: January 1, 2026
//
public struct Probe {}
""")
example(accepts = "tsdoc_file_header", path = "swift/Probe.swift", text = r"""/**
 *  @file swift/Probe.swift
 *  @author Selftest
 *  @date January 1, 2026
 *  @brief One staged fixture for one rule.
 */
public struct Probe {}
""")
example(accepts = "tsdoc_file_header", path = "swift/Probe.swift", text = source_file("swift/Probe.swift", r"""public struct Probe {
    /// - Warning: This may move storage, which invalidates every `view()`, `span()` and `row()`
    ///   pointer obtained before the call.
    public func reserve() {}
}
"""))
example(rejects = "tsdoc_file_header", path = "swift/Probe.swift", text = r"""import Foundation
""")
example(rejects = "tsdoc_file_header", path = "javascript/probe.ts", text = r"""/**
 *  @brief Probes a value.
 *  @file javascript/probe.ts
 *  @author Selftest
 *  @date January 1, 2026
 */
export function probe(): void {}
""")
check("tsdoc_tag_syntax", paths = TYPESCRIPT_SOURCES, view = "raw", **TSDOC_TAG_SYNTAX)
example(rejects = "tsdoc_tag_syntax", path = "javascript/probe.ts", text = source_file("javascript/probe.ts", r"""/**
 *  Probes a value.
 *  @param {number} value - The value.
 */
export function probe(value: number): void {}
"""))
check("tsdoc_references_linked", paths = TYPESCRIPT_SOURCES, view = "raw", unless = ["code"],
      patterns = {"docblock": DOCBLOCK_LINE, "call": r"(^|[^A-Za-z0-9_.`{])[A-Za-z_][A-Za-z0-9_]*\(\)", "code": r"(;|=)\s*(//.*)?$|\s=\s"},
      message = "{path} references a function as a call in a doc;\n" +
                "            write {@link name} for an export, or wrap a method call in backticks:")
example(rejects = "tsdoc_references_linked", path = "javascript/probe.ts", text = source_file("javascript/probe.ts", r"""/** Wraps probe() once. */
export function probe(): void {}
"""))
example(accepts = "tsdoc_references_linked", path = "javascript/probe.ts", text = source_file("javascript/probe.ts", r"""/**
 *  Wraps {@link probe} once.
 *  @param value - The value.
 */
export function probe(value: number): void {}
"""))
check("tsdoc_continuation_two_spaces", _tsdoc_continuation_two_spaces, paths = TYPESCRIPT_SOURCES, view = "raw",
      patterns = {"narrow": r"^\s*\* [^\s]"})
example(rejects = "tsdoc_continuation_two_spaces", path = "test/probe.mjs", text = source_file("test/probe.mjs", r"""/**
 * Probes a value.
 *
 * @returns Nothing at all.
 */
export function probe() {}
"""))
check("tsdoc_brief_only_in_header", _tsdoc_brief_only_in_header, paths = TYPESCRIPT_SOURCES, view = "raw",
      patterns = {"brief": r"^\s*\*\s*@brief"})
example(rejects = "tsdoc_brief_only_in_header", path = "test/probe.mjs", text = source_file("test/probe.mjs", r"""/**
 *  @brief Probes a value.
 */
export function probe() {}
"""))
example(accepts = "tsdoc_brief_only_in_header", path = "test/probe.mjs", text = r"""#!/usr/bin/env node
/**
 *  @file test/probe.mjs
 *  @author Selftest
 *  @date January 1, 2026
 *  @brief Probes a value.
 */

/** Probes a value once. */
export function probe() {}
""")
check("tsdoc_above_declarations", _tsdoc_above_declarations, paths = TYPESCRIPT_SOURCES, view = "raw",
      patterns = {"comment": "^//([^/]|$)", "declaration": r"^(export\s+)?(default\s+)?(declare\s+)?(abstract\s+)?(async\s+)?" +
                                                          r"(function|class|enum|interface|type|const|let|var)\s"})
example(rejects = "tsdoc_above_declarations", path = "javascript/probe.ts", text = source_file("javascript/probe.ts", r"""// The probe's shared state.
let probeState: number = 0;
"""))
example(accepts = "tsdoc_above_declarations", path = "javascript/probe.ts", text = source_file("javascript/probe.ts", r"""/** The probe's shared state. */
let probeState: number = 0;

export function probe(): void {
    // Reset before every call.
    probeState = 0;
}
"""))
example(accepts = "tsdoc_above_declarations", path = ".cmake-format.py", text = r"""# How wide a line may run.
line_width = 120
""")
check("javascript_exports_named", paths = ["javascript/*.ts"], exclude = ["*.d.ts"], view = "code",
      patterns = {"default": r"^export\s+default\b"},
      message = "{path} exports a default, which every new name would have to join by hand; export each name:")
example(rejects = "javascript_exports_named", path = "javascript/probe.ts", text = source_file("javascript/probe.ts", r"""export default { probe };
"""))
example(accepts = "javascript_exports_named", path = "javascript/probe.ts", text = source_file("javascript/probe.ts", r"""export { probe, probes } from "./types.js";
"""))
check("javascript_entry_imported_by_name", paths = within(["test", "bench"], [".js", ".mjs", ".ts", ".mts"]), view = "raw",
      patterns = {"path": r"[\"'](\.\./)+javascript/(dist/(esm|cjs)/)?(numkong|stringzilla|usearch|ustore|uform|ucall)\.(js|ts)[\"']"},
      message = "{path} imports the package's entry by its path; import it by the package's name, as users do:")
example(rejects = "javascript_entry_imported_by_name", path = "test/probe.mjs", text = source_file("test/probe.mjs", r"""import { dot } from "../javascript/dist/esm/numkong.js";
"""))
example(accepts = "javascript_entry_imported_by_name", path = "test/probe.mjs", text = source_file("test/probe.mjs", r"""import { dot } from "numkong";
import { relaxedProbe } from "../javascript/dist/esm/wasm-probes.js";
"""))
check("python_module_fields", _python_module_fields, paths = ["*.py", "*.pyi"], view = "raw")
example(rejects = "python_module_fields", path = "python/probe.py", text = "\"\"\"Probes a value.\"\"\"\n")
example(accepts = "python_module_fields", path = "python/probe.py", text = source_file("python/probe.py", r"""PROBE_VALUE = 1
"""))
check("python_attributes_use_docstrings", _python_attributes_use_docstrings, paths = ["*.py", "*.pyi"], view = "raw",
      patterns = {"comment": r"^\s*#", "assignment": r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*(:[^=]+)?=[^=]"})
example(rejects = "python_attributes_use_docstrings", path = "python/probe.py", text = source_file("python/probe.py", r"""# Buffer-compatible inputs accepted by most functions.
BufferType = bytes | memoryview
"""))
example(accepts = "python_attributes_use_docstrings", path = "python/probe.py", text = source_file("python/probe.py", "BufferType = bytes | memoryview\n\"\"\"Buffer-compatible inputs accepted by most functions.\"\"\"\n\n# region Helpers\n\n\ndef probe(values):\n    \"\"\"Counts the values.\"\"\"\n    # Counted once, so the loop below never re-reads it.\n    total = len(values)\n    return total\n\n\nsettings = {\n    # Wide enough for every kernel.\n    \"width\": 120,\n}\n# endregion Helpers\n"))
example(accepts = "python_attributes_use_docstrings", path = "golang/probe.go", text = source_file("golang/probe.go", r"""package bindings

// Probe reads every entry; for example:
//
//	probe := bindings.NewProbe()
//	defer probe.Close()
func Probe() {}
"""))
check("python_arguments_unaligned", paths = ["*.py", "*.pyi"], view = "raw",
      patterns = {"aligned": r"^\s+[A-Za-z_][A-Za-z0-9_]*( \([^)]*\))?:  +[^\s#]", "table": r"\S\s+#\s"}, unless = ["table"],
      message = "{path} aligns docstring arguments into a column by hand; put one space after the colon:")
example(rejects = "python_arguments_unaligned", path = "python/probe.py", text = source_file("python/probe.py", "\"\"\"Probes a value.\n\nArgs:\n    value:   The value.\n    count:   How many times.\n\"\"\"\n"))
example(accepts = "python_arguments_unaligned", path = "python/probe.py", text = source_file("python/probe.py", "\"\"\"Probes a value.\n\nArgs:\n    value: The value.\n    count: How many times.\n\"\"\"\n"))
example(accepts = "python_arguments_unaligned", path = "python/probe.py", text = source_file("python/probe.py", "\"\"\"Writes rows of:\n\n    mp4:       binary        # one clip\n    captions:  list<string>  # its descriptions\n\"\"\"\n"))

# endregion Binding Docs

# region Comments and Prose

PROSE_SOURCES = C_COMMENTED + ["*.rs", "*.go", "*.swift", "*.zig", "*.mojo", "*.ts", "*.mts", "*.js", "*.mjs", "*.cjs", "*.py", "*.pyi", "*.md"]

def _arrow_prose_lines(c):
    """The numbers and texts of added lines outside fences and @code or @verbatim blocks, the lines arrow checks read."""
    selected = []
    inside_fence = False
    inside_code = False
    for index, line in enumerate(c.lines()):
        body = re.sub(r"^\s*(//[/!]?|#|\*)?\s*", "", line, 1)
        if body.startswith("```"):
            inside_fence = not inside_fence
            continue
        if re.search("@(code|verbatim)", line):
            inside_code = True
        if re.search("@end(code|verbatim)", line):
            inside_code = False
            continue
        if not inside_fence and not inside_code and c.is_added(index + 1):
            selected.append([index + 1, line])
    return selected

def _ascii_arrows(c):
    path = c.path()
    if path.endswith(".py") or path.endswith(".pyi") or path.endswith(".mojo"):
        comment_opener = "#"
    elif path.endswith(".md"):
        comment_opener = r"^\s*#|^\s*\*(\s|$)"
    else:
        comment_opener = r"//|/\*|^\s*\*(\s|$)"
    arrows = []
    for number, line in _arrow_prose_lines(c):
        prose = re.sub(r'"(\\.|[^"\\])*"', '""', without_code_spans(line))
        prose = re.sub(r"@c\s+[^\s]+", "C", prose)
        if re.search("((" + comment_opener + ").*(<->|->|<-([^-]|$)))", prose):
            arrows.append("line %d: %s" % (number, line))
    if not arrows:
        return []
    return [c.deny(arrows, "%s writes an arrow as '->', '<-' or '<->' in a comment - prose takes → ← ↔, and the same goes for ≤ ≥ ≠ × … ∈:" % path)]

check("ascii_arrows", _ascii_arrows, paths = PROSE_SOURCES, view = "raw", patterns = {"arrow": "->|<-"})
example(rejects = "ascii_arrows", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Maps a key -> a value. */
int probe(void);
"""))
example(accepts = "ascii_arrows", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Tabulates the probe.
 *
 *  @code{.py}
 *  url = "https://www.unicode.org/Public/UCD/latest/ucd/UnicodeData.txt"
 *  @endcode
 */
int probe(void);
"""))
example(accepts = "ascii_arrows", path = "README.md", text = source_file("README.md", r"""<code>→ ↘</code> = movement direction
"""))
example(rejects = "ascii_arrows", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""int probe(void); // takes the value <-
"""))
example(accepts = "ascii_arrows", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Pads each row to a whole cache line, as the stride says [bytes].
 *  Reads never cross into the next row, and writes never touch the padding at all. */
int probe(void);
"""))
example(accepts = "ascii_arrows", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""/// Allocates through the pool.
///
/// ```rust
/// fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
///     todo!()
/// }
/// ```
pub fn probe() {}
"""))
example(accepts = "ascii_arrows", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Loads two lanes.
 *
 *  @code{.c}
 *      bfloat16x8_t first = vreinterpretq_bf16_s16(pair.val[0]);
 *  @endcode
 */
int probe(void);
"""))
example(accepts = "ascii_arrows", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Probes a value. */
static inline int probe(void) {
    // Allocates `2^scale` vertices per community.
    return 0;
}
"""))
example(rejects = "ascii_arrows", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Converts F16<->F32 in hardware. */
int probe(void);
"""))

def _unicode_arrows_spaced(c):
    glued = ["line %d: %s" % (number, line) for number, line in _arrow_prose_lines(c)
             if re.search(r"[^\s](→|←|↦|↔)|(→|←|↦|↔)[^\s]", without_code_spans(line))]
    if not glued:
        return []
    return [c.deny(glued, "%s glues a Unicode arrow to its neighbours; write a space on each side, as in FP8 → FP16:" % c.path())]

check("unicode_arrows_spaced", _unicode_arrows_spaced, paths = PROSE_SOURCES, view = "raw", patterns = {"arrow": "→|←|↦|↔"})
example(rejects = "unicode_arrows_spaced", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Converts FP8→FP16 in one instruction. */
int probe(void);
"""))
example(accepts = "unicode_arrows_spaced", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Converts FP8 → FP16 in one instruction. */
static inline int probe(void) {
    // Spelled `a→b` in code.
    return 0;
}
"""))
example(accepts = "unicode_arrows_spaced", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Marks helpers with @c __arm_locally_streaming and calls <tt>probe(values, count)</tt> once. */
int probe(void);
"""))

def _docblock_without_backticks(c):
    if not c.hits("tick"):
        return []
    lines = c.lines()
    spans = []
    inside = False
    in_code = False
    for number in c.hit_lines(["open", "code", "tick", "end", "close"]):
        inside = inside or c.has("open", number)
        in_code = in_code or (inside and c.has("code", number))
        if c.has("tick", number) and c.is_added(number) and ((inside and not in_code) or c.has("slashes", number)):
            spans.append("line %d: %s" % (number, lines[number - 1]))
        if inside and c.has("end", number):
            in_code = False
        if c.has("close", number):
            inside = False
            in_code = False
    if not spans:
        return []
    return [c.deny(spans, "%s puts a backtick span in a docblock; write @c name, @p parameter, <tt>span</tt> or @code{.language}:" % c.path())]

check("docblock_without_backticks", _docblock_without_backticks, paths = C_COMMENTED, view = "raw",
      patterns = dict(CODE_EDGES, open = r"^\s*/\*[*!]", tick = "`", close = r"\*/", slashes = r"^\s*//[/!]"))
example(rejects = "docblock_without_backticks", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Reads @p `value` once. */
int probe(int value);
"""))
example(accepts = "docblock_without_backticks", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Probes a value. */
static inline int probe(void) {
    // Reads `value` once.
    return 0;
}
"""))
example(accepts = "docblock_without_backticks", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Reads @p value once, never a backticked token. */
int probe(int value);
"""))

check("usage_label_absent", paths = PROSE_SOURCES, exclude = ["*.py", "*.pyi", "*.go"], view = "raw",
      patterns = {"label": r"^\s*(\*|//[/!]?|#)\s*(Usage|Commands|Example usage|Examples?|Invocation|Or locally|Run)( [a-z]+)?:\s*$"},
      message = "{path} labels a code block with a pseudo-heading; introduce it with a sentence ending in a colon:")
example(rejects = "usage_label_absent", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Probes the build.
 *
 *  Usage:
 *
 *  @code{.sh}
 *  cmake -B build_release
 *  @endcode
 */
int probe(void);
"""))

def _empty_comment_lines_single(c):
    lines = c.lines()
    doubled = []
    previous = 0
    for number in c.hit_lines("empty"):
        if (previous and number == previous + 1 and re.sub(r"\s", "", lines[number - 1]) == re.sub(r"\s", "", lines[previous - 1]) and
            (c.is_added(number) or c.is_added(previous))):
            doubled.append("line %d: a second empty comment line" % number)
        previous = number
    if not doubled:
        return []
    return [c.deny(doubled, "%s leaves two empty comment lines in a row; keep one between paragraphs:" % c.path())]

check("empty_comment_lines_single", _empty_comment_lines_single, paths = PROSE_SOURCES, view = "raw",
      patterns = {"empty": r"^\s*(\*|///?!?)\s*$"})
example(rejects = "empty_comment_lines_single", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Probes the build.
 *
 *
 *  @section probe_details Details
 *
 *  Nothing else.
 */
int probe(void);
"""))
example(accepts = "empty_comment_lines_single", path = "mojo/probe.mojo", text = source_file("mojo/probe.mojo", r"""def erase[Scratch: AnyType, //](context: Context) -> Context:
    return context
"""))
example(accepts = "empty_comment_lines_single", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""#define probe_read_(header, width) \
    *width = header->column_count;
"""))
example(accepts = "empty_comment_lines_single", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""#define probe_field_(pointer) ((pointer)->field)
"""))

check("backward_references", paths = PROSE_SOURCES, view = "raw",
      patterns = {"history": r"(?i)(//|/\*|^\s*\*).*\b(used to be|no longer|was formerly|previously|as before)\b"},
      message = "{path} has a backward-looking comment - describe the present, git holds the history:")
example(rejects = "backward_references", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** This member used to be a pointer. */
int probe(void);
"""))

def _sibling_justification(c):
    siblings = "(?i)" + "|".join(c.setting("sibling_projects"))
    lines = c.lines()
    excuses = [line for line in added_hit_lines(c, ["relation"]) if re.search(r"(//|/\*|^\s*\*)", lines[line - 1]) and
               not re.search(r'^\s*#\s*include\s*[<"][^>"]*[>"]\s*//\s*`[^`]*`(,\s*`[^`]*`)*\s*$', lines[line - 1]) and
               re.search(siblings, lines[line - 1]) and
               not re.search(r"(?i)\b(ships?|provides?|supplies|computes?|generates?|depends? on|vendored|submodule|requires?|installs?|see|@see)\b", lines[line - 1])]
    if not excuses:
        return []
    return [c.deny(excuses, "%s justifies a decision by another repo - state what this code does and why:" % c.path())]

check("sibling_justification", _sibling_justification, paths = PROSE_SOURCES, view = "raw",
      patterns = {"relation": r"(?i)\b(match(es|ing)?|mirrors?|mimics?|borrow(s|ed)?|follow(s|ing)?|same|like|takes|convention|idiom|shape|" +
                              r"split|the way|sibling)\b"})
example(rejects = "sibling_justification", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Mirrors the convention @sibling_projects@ uses for its tables. */
int probe(void);
"""))
example(accepts = "sibling_justification", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** The @sibling_projects@ library computes the reference hashes this kernel is checked against. */
int probe(void);
"""))
example(accepts = "sibling_justification", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""#include <@sibling_projects@/types.hpp> // \`string_view\`
inline bool probe(string_view text) noexcept { return text.empty(); }
"""))

def _proper_names_capitalized(c):
    miscased = added_hit_lines(c, ["dtype"])
    for line in added_hit_lines(c, ["names"]):
        text = c.lines()[line - 1]
        if not re.search(r"^\s*(//|/\*|\*|#)", text):
            continue
        if re.search(PROPER_NAMES, re.sub(r"https?://[^\s]*", "", re.sub("`[^`]*`|\"[^\"]*\"", "", text))):
            miscased.append(line)
    if not miscased:
        return []
    return [c.deny(miscased, "%s miscases a name; write DType, NVIDIA, NumPy, AArch64, x86, NEON, SVE and RVV:" % c.path())]

PROPER_NAMES = r"\b(Nvidia|Aarch64|X86|Neon|Sve|Rvv)\b|(^|[^A-Za-z0-9_./])numpy([^A-Za-z0-9_./]|$)"

check("proper_names_capitalized", _proper_names_capitalized, paths = PROSE_SOURCES, view = "raw",
      patterns = {"dtype": r"[A-Za-z_]Dtype|\bDtype\b", "names": PROPER_NAMES})
example(rejects = "proper_names_capitalized", path = "golang/probe.go", text = source_file("golang/probe.go", r"""package probe

// Probe reports the element type.
func (p Matrix) Dtype() string { return p.kind }
"""))
example(rejects = "proper_names_capitalized", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Runs on Nvidia Grace and on numpy arrays. */
int probe(void);
"""))
example(accepts = "proper_names_capitalized", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Runs on NVIDIA Grace, takes NumPy arrays through @c numpy.asarray, and reports a DType. */
int probe(void);
"""))
example(accepts = "proper_names_capitalized", path = "python/probe.py", text = source_file("python/probe.py", r"""# dependencies = ["numpy"]
"""))

# endregion Comments and Prose

# region C and C++ Idioms

C_FAMILY = ["*.hpp", "*.h", "*.c", "*.cpp", "*.cc", "*.cu", "*.cuh", "*.hip"]
CMAKE_FILES = ["CMakeLists.txt", "*/CMakeLists.txt", "*.cmake"]
IDENTIFIER = r"[A-Za-z_][A-Za-z0-9_]*"
IDENTIFIER_STARTS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_"
DIGITS = "0123456789"

def _without_strings(line):
    return re.sub(r'"([^"\\]|\\.)*"', "", line)

# Words that open a statement as a type opens a declaration, as `return value;` does.
DECLARATION_KEYWORDS = ["return", "case", "goto", "throw", "delete", "new", "else", "do", "sizeof", "alignof", "typename",
                        "using", "namespace", "operator", "co_return", "co_yield", "co_await"]

def without_external_names(c, numbers, lines):
    """`lines`, each line `numbers[i]` of the path, with each name a dependency owns blanked: a name a
    `third_party_identifier_prefixes` pattern starts, as `nk_cross_slab_bytes_ampere_k` or `fu::pool_t`, and a member of a
    value whose nearest visible declaration has such a type, as `arguments.depth_slabs` of a `nk_cross_tile_arguments_t
    arguments` or `arguments->depth_slabs` of a pointer to one."""
    prefixes = c.setting("third_party_identifier_prefixes")
    if not prefixes or not lines:
        return lines
    external = "(" + "|".join(prefixes) + ")"
    wanted = {number: True for number in numbers}
    # Per wanted line, from the column each segment starts at, each visible name's accessor: "." for a value of an external
    # type, "->" for a pointer to one, else "".
    visible = {}
    scopes = [{}]
    parameters = {}
    parentheses = 0
    code = blank(c.lines(view = "code"), "literals")
    for index in range(len(code)):
        number = index + 1
        text = code[index]
        pieces = []
        start = 0
        for found in re.finditer("[(){};]", text):
            pieces.append([start, text[start:found.end()], found.group(0)])
            start = found.end()
        pieces.append([start, text[start:], ""])
        for column, segment, character in pieces:
            for found in re.finditer(r"(^|[^A-Za-z0-9_:])(?:::)?([A-Za-z_][A-Za-z0-9_:]*)(<(?:[^;()<>]|<[^;()<>]*>)*>)?(\s+(?:const|volatile))*" +
                                     r"(\s+[*&]*|[*&]+\s+)(\s*(?:const|volatile|restrict|__restrict|__restrict__)\s+)*(" +
                                     IDENTIFIER + r")\s*[;={,)\[]", segment):
                if found.group(2) in DECLARATION_KEYWORDS:
                    continue
                accessor = ""
                if re.match(external, found.group(2)):
                    accessor = "->" if "*" in found.group(5) else "."
                # A parameter belongs to the body its list opens, if one follows.
                if parentheses:
                    parameters[found.group(7)] = accessor
                else:
                    scopes[-1][found.group(7)] = accessor
            if number in wanted:
                seen = {}
                for scope in scopes:
                    seen.update(scope)
                if parentheses:
                    seen.update(parameters)
                visible.setdefault(number, []).append([column, seen])
            if character == "(":
                parentheses += 1
            elif character == ")" and parentheses:
                parentheses -= 1
            elif character == "{" and parentheses:
                scopes.append({})
            elif character == "{":
                scopes.append(parameters)
                parameters = {}
            elif character == "}" and len(scopes) > 1:
                scopes.pop()
            elif character == ";" and not parentheses:
                parameters = {}
    names = r"(^|[^A-Za-z0-9_:])(?:::)?" + external + "[A-Za-z0-9_]*(::" + IDENTIFIER + ")*"
    members = r"((^|[^A-Za-z0-9_.:>])(" + IDENTIFIER + r")\s*(\.|->))\s*" + IDENTIFIER
    blanked = []
    for number, line in zip(numbers, lines):
        text = line
        for pattern in [members, names]:
            kept = ""
            end = 0
            for found in re.finditer(pattern, text):
                if pattern == members:
                    seen = {}
                    for column, scope in visible.get(number, []):
                        if column > found.start(3):
                            break
                        seen = scope
                    if seen.get(found.group(3)) != found.group(4):
                        continue
                # Blanking past the first group keeps the boundary and any receiver.
                start = found.start() + len(found.group(1))
                kept += text[end:start] + " " * (found.end() - start)
                end = found.end()
            text = kept + text[end:]
        blanked.append(text)
    return blanked

def _head_include_identifiers(t):
    """Every identifier the HEAD headers under include/ spell, which a new file may reuse."""
    names = {}
    for path in t.files("head", ["include/*"]):
        text = t.read("head", path)
        if text != None and not "\x00" in text:
            for name in re.findall(r"\b" + IDENTIFIER, text):
                names[name] = True
    return names

fact("head_include_identifiers", _head_include_identifiers)

def _abbreviations_spelled_out(c):
    refused = c.setting("abbreviations_refused")
    unquoted = c.lines(view = "prose")
    # A refused word as one underscore-separated segment of some token, the only lines the loop below can report.
    candidate = "(?i)(^|[^A-Za-z])(" + "|".join(refused) + ")([^A-Za-z0-9]|$)"
    numbers = [number for number in c.added() if number <= len(unquoted) and re.search(candidate, unquoted[number - 1])]
    if not numbers:
        return []
    checked = without_external_names(c, numbers, [unquoted[number - 1] for number in numbers])
    previous_text = c.read("head", c.path())
    if previous_text == None:
        existing = c.fact("head_include_identifiers")
    else:
        existing = {name: True for name in re.findall(IDENTIFIER, previous_text)}
    banned = {word: True for word in refused}
    defined = {}
    declared = {}
    for line in c.lines(view = "code"):
        macro = re.match(r"\s*#\s*define\s+(" + IDENTIFIER + ")", line)
        if macro:
            defined[macro.group(1)] = True
        for name in re.findall(IDENTIFIER, line):
            declared[name] = True
    raw = c.lines()
    abbreviated = []
    for number, line in zip(numbers, checked):
        prose = re.match(r"\s*(\*(\s|$)|/\*|//)", line) != None
        if prose:
            line = re.sub(r'"[^"]*"', "", line)
            line = re.sub("`[^`]*`", "", line)
            line = re.sub("<tt>[^\x01]*\x01", "", line.replace("</tt>", "\x01"))
            line = re.sub(r"@[pc]\s+[^\s]+", "", line)
        previous = ""
        in_std_chain = False
        end = 0
        for found in re.finditer(IDENTIFIER, line):
            token = found.group(0)
            accessor = line[end:found.start()]
            end = found.end()
            standard = accessor == "::" and (previous == "std" or in_std_chain)
            in_std_chain = standard
            previous = token
            if not any([segment.lower() in banned for segment in token.split("_")]):
                continue
            if re.search(r"(\.|->)$", accessor) or standard:
                continue
            if token == token.upper() and not token in defined:
                continue
            if prose and (token in declared or token == token.upper()):
                continue
            if (prose and not "_" in token) or not token in existing:
                abbreviated.append("    %s: %s" % (token, raw[number - 1]))
                break
    if not abbreviated:
        return []
    return [c.deny(abbreviated, "%s abbreviates a word this project spells out; write `high`, `low`, `accumulator`, and so on:" % c.path())]

check("abbreviations_spelled_out", _abbreviations_spelled_out, paths = C_COMMENTED, view = "raw")
example(rejects = "abbreviations_spelled_out", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""static inline int probe(int sum_hi) { return sum_hi; }
"""))
example(accepts = "abbreviations_spelled_out", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Splits the word into its high and low halves, never into a hint or a lookup. */
static inline int probe(int sum_high) { return sum_high; }
"""))
example(accepts = "abbreviations_spelled_out", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""#include <asm/hwprobe.h>
inline bool zabha(unsigned long extensions) noexcept { return extensions & RISCV_HWPROBE_EXT_ZABHA; }
"""))
example(accepts = "abbreviations_spelled_out", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline int probe() noexcept { return ::nk_tmp_k; }
"""), settings = {"abbreviations_refused": ["tmp"], "third_party_identifier_prefixes": ["nk_"]})
example(accepts = "abbreviations_spelled_out", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""inline std::filesystem::path probe() { return std::filesystem::temp_directory_path(); }
"""))
example(rejects = "abbreviations_spelled_out", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""#define PROBE_TMP_WORDS 4
"""))
example(rejects = "abbreviations_spelled_out", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Copies the tmp value into place. */
static inline int probe(int value) { return value; }
"""))
example(accepts = "abbreviations_spelled_out", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline char const *probe_key() noexcept { return "obj"; }
inline char const *probe_cases() noexcept {
    return R"json([
{"comment": "an obj property"}
])json";
}
"""))
example(accepts = "abbreviations_spelled_out", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Reads @p buffer with CNT, as <tt>buffer[0]</tt> does, and widens the value. */
static inline int probe(int const *buffer) { return buffer[0]; }
"""))
example(accepts = "abbreviations_spelled_out", path = "include/@project_include_prefix@/probe/serial.h",
        head = {"include/@project_include_prefix@/probe.h": source_file("include/@project_include_prefix@/probe.h", "typedef int const *probe_buf_t;\n")},
        files = {"include/@project_include_prefix@/probe.h": source_file("include/@project_include_prefix@/probe.h", "typedef int const *probe_buf_t;\n")},
        text = source_file("include/@project_include_prefix@/probe/serial.h",
                           "/** Reads the first value. */\nstatic inline int probe_serial(probe_buf_t values) { return values[0]; }\n"))

def _template_parameters(c):
    """Lists `[line, words]` per template parameter an added line touches, its default and any `...` dropped."""
    lines = c.lines(view = "code")
    parameters = []
    depth = 0
    parameter = ""
    changed = False
    resume = 0
    # A walk starts at a `template <` line and runs until a line ends outside every parameter list.
    for start in c.hit_lines("template"):
        if start < resume:
            continue
        for number in range(start, len(lines) + 1):
            resume = number + 1
            code = lines[number - 1]
            for _ in range(len(code) + 1):
                if code == "":
                    break
                if not depth:
                    opener = re.search(r"(^|[^A-Za-z0-9_])template\s*<", code)
                    if not opener:
                        break
                    code = code[opener.end():]
                    depth = 1
                    parameter = ""
                    changed = False
                if code == "":
                    changed = changed or c.is_added(number)
                    break
                character = code[0]
                code = code[1:]
                if c.is_added(number):
                    changed = True
                closed = character == "," and depth == 1
                if character == "<":
                    depth += 1
                elif character == ">":
                    depth -= 1
                    closed = depth == 0
                if closed:
                    declaration = re.sub("=.*", "", parameter, 1).replace("...", " ").strip()
                    if changed and declaration:
                        parameters.append([number, re.split(r"\s+", declaration)])
                    parameter = ""
                    changed = False
                    continue
                parameter += character
            if not depth:
                break
            parameter += " "
    return parameters

def _template_parameter_names(c):
    names = ["line %d: %s" % (number, " ".join(words)) for number, words in _template_parameters(c)
             if len(words) > 1 and re.fullmatch(IDENTIFIER, words[-1]) and not words[-1].endswith("_")]
    if not names:
        return []
    return [c.deny(names, "%s exposes a template parameter name; append an underscore and define public aliases inside:" % c.path())]

check("template_parameter_names", _template_parameter_names, paths = C_SOURCES, view = "code", when = "always",
      patterns = {"template": r"(^|[^A-Za-z0-9_])template\s*<"})
example(rejects = "template_parameter_names", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""template <typename value_type_,
          unsigned width>
struct probe {};
"""))
example(accepts = "template_parameter_names", path = "include/@project_include_prefix@/probe.metal", text = source_file("include/@project_include_prefix@/probe.metal", r"""template <typename stage_type_, uint dtype_>
struct probe {
    using stage_t = stage_type_;
    static constexpr uint dtype = dtype_;
};
"""))
example(rejects = "template_parameter_names", path = "include/@project_include_prefix@/probe.metal", text = source_file("include/@project_include_prefix@/probe.metal", r"""template <typename stage_t, uint dtype>
struct probe {};
"""))
example(accepts = "template_parameter_names", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""/** Keeps no thread_local counter; the executor owns per-thread state. */
inline int probe() noexcept { return 0; }
"""))
example(accepts = "template_parameter_names", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""static inline int probe(void) { return 0; }
"""))

def _split_string_literal_pinned(c):
    unpinned = ["%d: %s" % (hit.line, hit.text) for hit in c.hits("open") if not c.has("pinned", hit.line) and c.has("fragment", hit.line + 1)]
    if not unpinned:
        return []
    return [c.deny(unpinned, "%s splits a string literal without a trailing `//` pin;\n" % c.path() +
                             "            end every fragment but the last with `\" //`:")]

check("split_string_literal_pinned", _split_string_literal_pinned, paths = C_COMMENTED, view = "raw",
      patterns = {"open": r'"\s*$', "pinned": r"//\s*$", "fragment": r'^\s*(u8|[uUL])?R?"'})
example(rejects = "split_string_literal_pinned", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""static char const *const probe_text = "first half "
                                "second half";
"""))
example(accepts = "split_string_literal_pinned", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""static char const *const probe_text = "first half " //
                                "second half";
"""))
example(accepts = "split_string_literal_pinned", path = "include/@project_include_prefix@/probe.h",
        head = source_file("include/@project_include_prefix@/probe.h", "int settled(void);\n"),
        text = source_file("include/@project_include_prefix@/probe.h", "#define PROBE_FIRST \"first\"\n\n\"second\";\n").replace("#pragma once\n\n#define", "#pragma once\n#define"))
example(rejects = "split_string_literal_pinned", path = "include/@project_include_prefix@/probe.hpp",
        head = source_file("include/@project_include_prefix@/probe.hpp", "static char const *const probe_text =\n                                \"second half\";\n"),
        text = source_file("include/@project_include_prefix@/probe.hpp", "static char const *const probe_text = \"first half \"\n                                \"second half\";\n"))

check("boolean_parameters", paths = C_SOURCES, view = "raw",
      patterns = {"switch": r"\bbool\s+[a-z_][a-z_0-9]*\s*[,)]", "named": r"\b(is|has|was|can|should|contains|empty|equals)_?",
                  "fallback": r"\bbool\s+fallback\b", "explicit": r"explicit\s+[a-z_][a-z_0-9]*\(\s*bool\s+[a-z_][a-z_0-9]*\)"},
      unless = ["named", "fallback", "explicit"],
      message = "{path} takes a bool parameter that selects behaviour - name the states in an enum:")
example(rejects = "boolean_parameters", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""int probe(int key, bool reverse);
"""))

# An unnamed `bool`, as in `bool = trait_v<type_>`, only selects a partial specialization, and no call site spells it.
def _boolean_template_parameters(c):
    flags = ["line %d: %s" % (number, " ".join(words)) for number, words in _template_parameters(c) if len(words) > 1 and "bool" in words[:-1]]
    if not flags:
        return []
    return [c.deny(flags, "%s takes a bool template parameter, which call sites spell as a bare true or false;\n" % c.path() +
                          "            name the states in an enum class, or pass the type the flag picks:")]

check("boolean_template_parameters", _boolean_template_parameters, paths = C_SOURCES, view = "code", when = "always",
      patterns = {"template": r"(^|[^A-Za-z0-9_])template\s*<"})
example(rejects = "boolean_template_parameters", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""template <typename value_type_,
          bool unsafe_ = false>
struct probe {};
"""))
example(accepts = "boolean_template_parameters", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""enum class probe_bounds_t { checked_k, unchecked_k };
template <typename value_type_, probe_bounds_t bounds_ = probe_bounds_t::checked_k, bool = std::is_integral_v<value_type_>>
struct probe {};
"""))

# The void-cast check as data, for a project to register over narrower paths.
VOID_DISCARDS = {
    "patterns": {"void": r"(^|[^A-Za-z0-9_])\(void\)\s*[A-Za-z_:(]"},
    "message": "{path} casts a result to void - bind it to a [[maybe_unused]] variable instead:",
}

check("void_discards", paths = C_SOURCES, view = "code", **VOID_DISCARDS)
example(rejects = "void_discards", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""static inline void probe(void) { (void)compute(); }
"""))
example(accepts = "void_discards", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""static inline int probe(void) PROBE_STREAMABLE_ { return 0; }
"""))

check("thread_local", paths = C_SOURCES, view = "raw", patterns = {"thread_local": r"\bthread_local\b", "comment": COMMENT_LINE},
      unless = ["comment"], message = "{path} declares a thread_local - hand the state to an object that owns it:")
example(rejects = "thread_local", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""static thread_local int probe_counter = 0;
"""))

LIBRARY_DIRECTORIES = ["c", "cpp", "include", "src", "python", "javascript", "swift", "golang", "java", "csharp"]
LIBRARY_EXTENSIONS = [".c", ".h", ".cpp", ".hpp", ".cu", ".cuh", ".hip", ".cc", ".cxx", ".mm"]
LIBRARY_HARNESSES = ["c/test.c", "src_stub/test.c", "cpp/test.cpp"]

check("filesystem_in_harnesses_only", paths = within(LIBRARY_DIRECTORIES, LIBRARY_EXTENSIONS), exclude = LIBRARY_HARNESSES, view = "raw",
      patterns = {"filesystem": r"\bstd::filesystem\b|#\s*include\s*<filesystem>", "comment": COMMENT_LINE}, unless = ["comment"],
      message = "{path} uses std::filesystem in library code - it is allowed only in test/, bench/ and tools/ harnesses:")
example(rejects = "filesystem_in_harnesses_only", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""#include <filesystem>
"""))
example(accepts = "filesystem_in_harnesses_only", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""#include <filesystem>
"""))

def _std_collections_absent(c):
    path = c.path()
    in_library = path.startswith(tuple([directory + "/" for directory in LIBRARY_DIRECTORIES + c.setting("library_directories")]))
    in_tools = path.startswith("tools/") and path.endswith((".c", ".h", ".cpp", ".hpp", ".cu", ".cuh", ".hip", ".cc"))
    if path in c.setting("std_collections_baseline_paths") or not (in_library or in_tools):
        return []
    reached = [line for line in added_hit_lines(c, ["std"]) if not c.has("comment", line) and not c.has("boundary", line)]
    if not reached:
        return []
    return [c.deny(reached, "%s uses a standard container, an owning std::string, std::pair or std::tuple - name a struct,\n" % c.path() +
                            "            view the caller's bytes, take %s, or move the code to a test/ or bench/\n" % c.setting("owning_replacements") +
                            "            harness:")]

check("std_collections_absent", _std_collections_absent, paths = ["*" + extension for extension in LIBRARY_EXTENSIONS],
      exclude = LIBRARY_HARNESSES, view = "raw",
      patterns = {"std": r"\bstd::(vector|pair|tuple|deque|list|forward_list|map|multimap|set|multiset|unordered_map|unordered_multimap|" +
                         r"unordered_set|unordered_multiset|queue|priority_queue|stack|valarray)\b|\bstd::(basic_|w|u8|u16|u32)?string\b|" +
                         r"#\s*include\s*<(vector|deque|list|forward_list|map|set|unordered_map|unordered_set|queue|stack|valarray)>",
                  "comment": COMMENT_LINE, "boundary": "vendor-boundary"})
example(rejects = "std_collections_absent", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""#include <vector>
"""))
example(rejects = "std_collections_absent", path = "python/probe.cpp", text = source_file("python/probe.cpp", r"""std::pair<int, int> probe_bounds(void);
"""))
example(accepts = "std_collections_absent", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""#include <vector>
std::vector<std::pair<int, int>> probe_pairs;
"""))
example(accepts = "std_collections_absent", path = "cpp/test.cpp", text = source_file("cpp/test.cpp", r"""#include <string>
#include <vector>
std::vector<std::string> probe_names;
"""))
example(rejects = "std_collections_absent", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""std::string probe_name;
"""))
example(accepts = "std_collections_absent", path = "tools/probe.cpp", text = source_file("tools/probe.cpp", r"""std::string_view probe_name;
st::vector<int> probe_items;
"""))
example(accepts = "std_collections_absent", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""#include <utility>
using probe_first_t = std::tuple_element_t<0, probe_types_t>;
"""))
example(rejects = "std_collections_absent", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline std::string probe_name() noexcept { return "probe"; }
"""))
example(accepts = "std_collections_absent", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline void probe(std::string_view name) noexcept { vendor_open(std::string {name}); } // vendor-boundary
"""))
example(rejects = "std_collections_absent", path = "tools/probe.cpp", text = source_file("tools/probe.cpp", r"""std::vector<int> probe_items;
"""))
example(accepts = "std_collections_absent", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""/** Holds one probe. */
struct probe_t {

    /** The value probed. */
    int value = 0;
#if defined(PROBE_EXTRA)

    /** The extra value. */
    int extra = 0;
#endif // PROBE_EXTRA
};
"""))
example(accepts = "std_collections_absent", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""/** Holds one probe. */
struct probe_t {

    /** The greeting, split by hand. */
    char const *greeting = "first half " //
                           "second half";

    /** The flag a kernel reads. */
    int flag = 0; // device-boundary
};
"""))
example(rejects = "std_collections_absent", path = "daemon/probe.cpp", text = source_file("daemon/probe.cpp", r"""std::vector<int> probe_items;
"""), settings = {"library_directories": ["daemon"]})
example(rejects = "std_collections_absent", path = "daemon/catalog/probe.cpp", text = source_file("daemon/catalog/probe.cpp", r"""std::vector<int> probe_items;
"""), settings = {"library_directories": ["daemon"]})

# That utilities header, unchanged in both trees of an example, so a new file may spell its names.
UTILITIES_HEADER = {"include/@project_include_prefix@/utilities/types.hpp": "template <typename value_type_, typename allocator_type_>\n" +
                    "using allocated_pointer = std::unique_ptr<value_type_, allocator_delete<value_type_, allocator_type_>>;\n"}
OWNING_NEW = r"(^|[^A-Za-z0-9_])(new\s*\(\s*std::nothrow\s*\)|delete(\s*\[\s*\]\s*|\s+)[A-Za-z_(*:])"

def _owning_new_absent(c):
    if not c.path().startswith(tuple([directory + "/" for directory in LIBRARY_DIRECTORIES + c.setting("library_directories")])):
        return []
    code = blank(c.lines(view = "code"), "literals")
    owned = [line for line in added_hit_lines(c, ["owning"]) if re.search(OWNING_NEW, code[line - 1]) and
             not re.search(r"operator\s+delete|=\s*delete", code[line - 1])]
    if not owned:
        return []
    return [c.deny(owned, "%s owns memory by hand with new (std::nothrow) or delete; build it with\n" % c.path() +
                          "            %s:" % c.setting("owning_replacements"))]

check("owning_new_absent", _owning_new_absent, paths = ["*" + extension for extension in LIBRARY_EXTENSIONS],
      exclude = LIBRARY_HARNESSES + ["*allocator*"], view = "code", patterns = {"owning": OWNING_NEW})
example(rejects = "owning_new_absent", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""probe_status_t probe_open(cluster_t **handle) noexcept {
    cluster_t *const cluster = new (std::nothrow) cluster_t {};
    if (!cluster) return probe_status_out_of_memory_k;
    if (!cluster->connect()) return delete cluster, probe_status_unreachable_k;
    *handle = cluster;
    return probe_status_success_k;
}
"""))
example(rejects = "owning_new_absent", path = "daemon/probe.cpp", text = source_file("daemon/probe.cpp", r"""void probe(std::size_t bytes) noexcept {
    std::unique_ptr<std::byte[]> const entry {new (std::nothrow) std::byte[bytes]};
}
"""), settings = {"library_directories": ["daemon"]})
example(accepts = "owning_new_absent", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""struct cluster_t {
    cluster_t(cluster_t const &) = delete;
    static void operator delete(void *address) noexcept;
};
template <typename allocator_type_>
probe_status_t probe_open(allocator_type_ const &allocator, cluster_t **handle) noexcept {
    // Never delete the cluster by hand: its allocated_pointer hands it back to the allocator.
    allocated_pointer<cluster_t, allocator_type_> cluster = allocate_unique<cluster_t>(allocator);
    if (!cluster) return probe_status_out_of_memory_k;
    if (!cluster->connect()) return probe_status_unreachable_k;
    *handle = cluster.release();
    return probe_status_success_k;
}
"""), head = UTILITIES_HEADER, files = UTILITIES_HEADER)
example(accepts = "owning_new_absent", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""int *const probe_values = new (std::nothrow) int[4];
"""))

SIBLING_NAMESPACES = r"(^|[^A-Za-z0-9_])(unum::(usearch|ucall|ustore|uform|datalake)|ashvardanian::(numkong|stringzilla|forkunion|smashtable))::"

def _sibling_namespaces_aliased(c):
    code = blank(c.lines(view = "code"), "literals")
    spelled = [line for line in added_hit_lines(c, ["spelled"]) if not c.has("declared", line) and
               any([found.group(2) != c.setting("project_namespace") for found in re.finditer(SIBLING_NAMESPACES, code[line - 1])])]
    if not spelled:
        return []
    return [c.deny(spelled, "%s spells a sibling's full namespace at a use site; alias it once at the top of the unit, as\n" % c.path() +
                            "            `namespace us = unum::usearch;` does, and spell the alias:")]

check("sibling_namespaces_aliased", _sibling_namespaces_aliased, paths = ["*.cpp"], view = "code", patterns = {
    "spelled": SIBLING_NAMESPACES,
    "declared": r"(^|[^A-Za-z0-9_])namespace\s+([A-Za-z_][A-Za-z0-9_]*\s*=|[A-Za-z_][A-Za-z0-9_:]*\s*\{)|(^|[^A-Za-z0-9_])using\s+namespace\s",
})
example(rejects = "sibling_namespaces_aliased", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""struct record_t {
    record_t *next = nullptr;
};
ashvardanian::smashtable::atomic_intrusive_stack<record_t> stack;
"""), settings = {"project_namespace": "unum::datalake"})
example(accepts = "sibling_namespaces_aliased", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""template class ashvardanian::smashtable::atomic_intrusive_stack<record_t>;
"""), settings = {"project_namespace": "ashvardanian::smashtable"})
example(accepts = "sibling_namespaces_aliased", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""namespace st = ashvardanian::smashtable;
using namespace ashvardanian::forkunion;
struct record_t {
    record_t *next = nullptr;
};
st::atomic_intrusive_stack<record_t> stack;
"""))
example(accepts = "sibling_namespaces_aliased", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""char const *const probe_name = "unum::datalake::catalog_t";
"""))

# The trees whose headers other projects include, beside the library directories a repository's settings add.
PUBLIC_HEADER_DIRECTORIES = ["include", "cpp"]

def _header_aliases_scoped(c):
    if not c.path().startswith(tuple([directory + "/" for directory in PUBLIC_HEADER_DIRECTORIES + c.setting("library_directories")])):
        return []
    scopes = _record_scopes(blank(c.lines(view = "code"), "literals"))
    unscoped = [line for line in added_hit_lines(c, ["alias"]) if scopes[line - 1] == ""]
    if not unscoped:
        return []
    return [c.deny(unscoped, "%s declares a namespace alias at global scope, so every includer inherits it; declare it\n" % c.path() +
                             "            inside the library's own namespace or the function that spells it:")]

check("header_aliases_scoped", _header_aliases_scoped, paths = ["*.h", "*.hpp", "*.cuh"], view = "code",
      patterns = {"alias": r"(^|[^A-Za-z0-9_])namespace\s+[A-Za-z_][A-Za-z0-9_]*\s*="})
example(rejects = "header_aliases_scoped", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""namespace util = unum::usearch::utilities;
namespace us = unum::usearch;
"""))
example(rejects = "header_aliases_scoped", path = "src/probe.hpp", text = source_file("src/probe.hpp", r"""namespace util = unum::usearch::utilities;
"""), settings = {"library_directories": ["src"]})
example(accepts = "header_aliases_scoped", path = "src/probe.hpp", text = source_file("src/probe.hpp", r"""namespace util = unum::usearch::utilities;
"""), settings = {"library_directories": []})
example(accepts = "header_aliases_scoped", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""namespace @project_namespace@ {

namespace st = ashvardanian::smashtable;

inline std::size_t probe_frames(std::size_t bytes) noexcept {
    namespace fu = ashvardanian::forkunion;
    return fu::round_up_to_multiple(bytes, sizeof(frame_unit_t));
}

} // namespace @project_namespace@
"""))

# A type, alias or function a C++ line declares, its name the first group.
DECLARED_NAMES = [
    r"(?:^|[^A-Za-z0-9_])(?:struct|class|union|enum)\s+(?:(?:class|struct)\s+)?(?:alignas\s*\([^()]*\)\s*|\[\[[^\]]*\]\]\s*)*" +
    r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:final\s*)?(?:\{|:[^:]|;|$)",
    r"(?:^|[^A-Za-z0-9_])using\s+([A-Za-z_][A-Za-z0-9_]*)\s*=",
    r"^\s*(?:(?:inline|static|constexpr|consteval|virtual|explicit|friend|extern|__host__|__device__|__global__|__forceinline__)\s+)*" +
    r"[A-Za-z_][A-Za-z0-9_:<>]*\s*(?:(?:const|volatile)\s+)?[*&]*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(",
]
DECLARED_KEYWORDS = ["noexcept", "sizeof", "alignof", "alignas", "decltype", "requires", "static_assert", "operator", "return", "explicit"]

def _c_header_prefixed_names(t):
    """Every prefixed name the C headers spell, which a C++ header completing an opaque handle keeps."""
    if not t.setting("project_include_prefix"):
        return {}
    prefix = t.setting("project_include_prefix") + "_"
    names = {}
    for path in t.files("proposed", ["*.h"]):
        text = t.read("proposed", path)
        if text != None and prefix in text:
            for name in re.findall(r"\b" + prefix + r"[A-Za-z0-9_]*", text):
                names[name] = True
    return names

fact("c_header_prefixed_names", _c_header_prefixed_names)

def _cpp_headers_declare_in_namespace(c):
    if not c.setting("project_include_prefix") or not c.path().startswith(tuple([directory + "/" for directory in PUBLIC_HEADER_DIRECTORIES + c.setting("library_directories")])):
        return []
    prefix = c.setting("project_include_prefix") + "_"
    linkage = c.lines(view = "code")
    code = blank(linkage, "literals")
    scopes = _record_scopes(code)
    stray = []
    for number in c.added():
        # A name with C linkage, such as a kernel a module loads by name, keeps its C spelling.
        if number > len(code) or scopes[number - 1] == "code" or re.match(r"\s*#", code[number - 1]) or \
           re.search(r"extern\s+\"C\"", linkage[number - 1]):
            continue
        for index in range(len(DECLARED_NAMES)):
            found = re.search(DECLARED_NAMES[index], code[number - 1])
            if found == None or found.group(1) in DECLARED_KEYWORDS:
                continue
            name = found.group(1)
            if name.startswith(prefix) and name in c.fact("c_header_prefixed_names"):
                break
            if name.startswith(prefix):
                stray.append("line %d: %s carries the %s prefix the namespace already spells" % (number, name, prefix))
                break
            if scopes[number - 1] == "" and index < 2 and "namespace" in scopes:
                stray.append("line %d: %s is declared outside the namespace the header opens" % (number, name))
                break
    if not stray:
        return []
    return [c.deny(stray, "%s declares C-style names in a C++ header; declare them inside %s and drop the prefix:" % (
        c.path(), c.setting("project_namespace")))]

check("cpp_headers_declare_in_namespace", _cpp_headers_declare_in_namespace, paths = ["*.hpp", "*.cuh"], view = "code")
example(rejects = "cpp_headers_declare_in_namespace", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""enum class @project_include_prefix@_dense_verb_t : std::uint32_t {
    insert_k = 1,
};
constexpr std::string_view @project_include_prefix@_dense_verb_name(@project_include_prefix@_dense_verb_t verb) noexcept { return "insert"; }
"""))
example(accepts = "cpp_headers_declare_in_namespace", path = "src/probe.hpp", text = source_file("src/probe.hpp", r"""inline int @project_include_prefix@_scalar_of(int dtype) noexcept { return dtype; }
"""), settings = {"library_directories": []})
example(accepts = "cpp_headers_declare_in_namespace", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""inline int _probe_helper() noexcept { return 0; }
"""), settings = {"project_include_prefix": ""})
example(accepts = "cpp_headers_declare_in_namespace", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""namespace @project_namespace@ {
inline constexpr int bytes_k = sizeof(int) * @project_include_prefix@_align();
} // namespace @project_namespace@
"""))
example(rejects = "cpp_headers_declare_in_namespace", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""struct nvdec_state_t;

namespace @project_namespace@ {
struct video_session_t {
    nvdec_state_t *decoder = nullptr;
};
} // namespace @project_namespace@
"""))
example(accepts = "cpp_headers_declare_in_namespace", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""namespace @project_namespace@ {
enum class dense_verb_t : std::uint32_t {
    insert_k = 1,
};
constexpr std::string_view dense_verb_name(dense_verb_t verb) noexcept { return "insert"; }
} // namespace @project_namespace@

template <>
struct std::hash<@project_namespace@::dense_verb_t> {};
"""))
# The C header declaring the handle sits unchanged in both trees, so only the C++ header completing it is judged.
C_HANDLE_HEADER = {"c/@project_include_prefix@/@project_include_prefix@.h": "typedef struct @project_include_prefix@_server_handle_t @project_include_prefix@_server_handle_t;\n"}
example(accepts = "cpp_headers_declare_in_namespace", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""struct @project_include_prefix@_server_handle_t {
    int descriptor = -1;
};
"""), head = C_HANDLE_HEADER, files = C_HANDLE_HEADER)

def _type_suffixes(c):
    verdicts = []
    concepts = [hit.line for hit in c.hits("concept")]
    if concepts:
        verdicts.append(c.deny(concepts, "%s suffixes a concept with '_t' - a concept names a requirement, not a type, so it takes no suffix:" % c.path()))
    lines = c.lines(view = "code")
    templates = []
    pending = False
    angles = 0
    changed = False
    declaration = ""
    for number, line in enumerate(lines, 1):
        if re.match(r"\s*#", line):
            continue
        code = _without_strings(line)
        opener = None if pending else re.search(r"(^|[^A-Za-z0-9_])template\s*<", code)
        if opener:
            code = code[opener.end() - 1:]
            pending = True
            angles = 0
            changed = False
            declaration = ""
        if not pending:
            continue
        if angles or code.startswith("<"):
            changed = changed or c.is_added(number)
            position = len(code)
            for offset in range(len(code)):
                if code[offset] == "<":
                    angles += 1
                elif code[offset] == ">":
                    angles -= 1
                    if angles == 0:
                        position = offset
                        break
            if angles:
                continue
            code = code[position + 1:]
        declaration = declaration + " " + code
        changed = changed or c.is_added(number)
        header = re.sub(r"[;{].*$", "", declaration, 1)
        if re.search(r"(^|[^A-Za-z0-9_])(struct|class)\s+[A-Za-z_][A-Za-z0-9_:]*_t(\s|$|[<:])", header):
            if changed:
                templates.append("line %d: %s" % (number, declaration))
            pending = False
        elif re.search(r"[;{}]", declaration) or re.search(r"^\s*(using|typedef|inline|static|void|auto)\s", declaration):
            pending = False
    if templates:
        verdicts.append(c.deny(templates, "%s suffixes a class template with '_t' - the template stays bare and the alias that materializes it carries the suffix:" % c.path()))
    suffixed = r"constexpr\s[^=(]*\s[A-Za-z0-9_]*_[kt]\s*="
    variables = []
    pending = False
    opened = False
    for number, line in enumerate(lines, 1):
        if re.match(r"\s*template\s*<", line):
            opened = c.is_added(number)
            if re.search(suffixed, line):
                if opened:
                    variables.append("line %d: %s" % (number, line))
            else:
                pending = True
            continue
        if pending and re.search(suffixed, line):
            if opened or c.is_added(number):
                variables.append("line %d: %s" % (number, line))
            pending = False
            continue
        if pending and re.search(r"\{\s*$", line):
            pending = False
            continue
        if pending and re.match(r"\s*(typename|class |std::|requires|[A-Za-z_]+ [A-Za-z_]+_|>)", line):
            continue
        pending = False
    if variables:
        verdicts.append(c.deny(variables, "%s suffixes a variable template with '_k' or '_t' - the template stays bare, like `template <typename type_> constexpr bool bounded`:" % c.path()))
    return verdicts

check("type_suffixes", _type_suffixes, paths = C_SOURCES, view = "raw", when = "always", patterns = {"concept": r"^\s*concept\s+[A-Za-z_]+_t\b"})
example(rejects = "type_suffixes", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""/** Half-precision types, judged against an error bound. */
template <typename scalar_type_>
constexpr bool bounded_k = sizeof(scalar_type_) == 2;
"""))
example(accepts = "type_suffixes", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""/** Half-precision types, judged against an error bound. */
template <typename scalar_type_>
constexpr bool bounded = sizeof(scalar_type_) == 2;

/** The tolerance every bounded type shares. */
constexpr double tolerance_k = 1e-3;
"""))
example(rejects = "type_suffixes", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""template <typename type_> struct probe_t;
"""))
example(rejects = "type_suffixes", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""template <
    typename first_type_,
    typename second_type_>
struct probe2_t;
"""))
example(accepts = "type_suffixes", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""template <typename value_type_> value_type_ probe() { struct local_t {}; return {}; }
"""))
example(accepts = "type_suffixes", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""template <typename type_> struct probe;
using probe_t = probe<int>;
"""))
example(rejects = "type_suffixes", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""template <typename type_> constexpr bool bounded_k = true;
"""))
example(accepts = "type_suffixes", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""/** Copies eight bytes with @c std::memcpy, never an unqualified memcpy or a pragma mark. */
inline void probe(void *to, void const *from) { std::memcpy(to, from, 8); }
"""))
HIP_WARP = """template <typename type_>
struct hip_warp {
    inline static constexpr u32_t width_k = hip_wave_lanes(type_::value);
};
"""
SMALL_PROBE = """template <typename value_type_>
inline bool probe(value_type_ value) noexcept {
    constexpr bool small_k = sizeof(value_type_) < 8;
    return small_k && value;
}
"""
example(rejects = "type_suffixes", path = "include/probe.hpp", head = source_file("include/probe.hpp", "template <typename type_>\nstruct probe;\n"),
        text = source_file("include/probe.hpp", "template <typename type_>\nstruct probe_t;\n"))
example(rejects = "type_suffixes", path = "include/probe.hpp", head = source_file("include/probe.hpp", "template <typename type_>\nstruct probe_t;\n"),
        text = source_file("include/probe.hpp", "template <typename value_type_>\nstruct probe_t;\n"))
example(accepts = "type_suffixes", path = "include/probe.hpp",
        head = source_file("include/probe.hpp", HIP_WARP),
        text = source_file("include/probe.hpp", HIP_WARP.replace("type_", "value_type_").replace("width_k = ", "width_k = 1 + ")))
example(rejects = "type_suffixes", path = "include/@project_include_prefix@/probe.hpp",
        head = source_file("include/@project_include_prefix@/probe.hpp", "template <typename value_type_>\nconstexpr bool bounded = sizeof(value_type_) < 8;\n"),
        text = source_file("include/@project_include_prefix@/probe.hpp", "template <typename value_type_>\nconstexpr bool bounded_k = sizeof(value_type_) < 8;\n"))
example(accepts = "type_suffixes", path = "include/@project_include_prefix@/probe.hpp",
        head = source_file("include/@project_include_prefix@/probe.hpp", SMALL_PROBE),
        text = source_file("include/@project_include_prefix@/probe.hpp", SMALL_PROBE.replace("value_type_>", "item_type_>").replace("sizeof(value_type_)", "sizeof(item_type_)")))

CONCRETE_TYPE_HEAD = (r"(^|[^A-Za-z0-9_])(struct|class)\s+((alignas|__attribute__|__declspec)\s*\(.*\)\s+|\[\[[^\]]*\]\]\s*|" +
                      r"[A-Z][A-Z0-9_]*(\([^)]*\))?\s+)*(" + IDENTIFIER + r"(::" + IDENTIFIER + r")*)\s*(final\s*)?(:[^:][^{]*)?$")

def _concrete_types_carry_suffix(c):
    raw = c.lines()
    unsuffixed = []
    statement = ""
    first = 0
    keyword = 0
    depth = 0
    typedefs = {}
    awaiting = None
    directive = False
    for number, line in enumerate(blank(c.lines(view = "code"), "literals"), 1):
        if directive or re.match(r"\s*#", line):
            directive = re.search(r"\\\s*$", line) != None
            continue
        if re.search(r"(^|[^A-Za-z0-9_])(struct|class)\s", line):
            keyword = number
        start = 0
        for found in re.finditer("[{};]", line):
            statement = statement + " " + line[start:found.start()]
            start = found.end()
            if not first and statement.strip():
                first = number
            changed = any([c.is_added(at) for at in range(first or number, number + 1)])
            if found.group(0) == "{":
                depth += 1
                if re.search(r"(^|[^A-Za-z0-9_])typedef\s+(struct|class)([^A-Za-z0-9_]|$)", statement):
                    typedefs[depth] = [keyword, changed]
                elif not re.search(r"(^|[^A-Za-z0-9_])(template\s*<|enum\s+(struct|class)([^A-Za-z0-9_]|$))", statement):
                    head = re.search(CONCRETE_TYPE_HEAD, statement.strip())
                    if head and changed and not re.search("_t_?$|^(promise_type|iterator|const_iterator)$", head.group(6)):
                        unsuffixed.append("line %d: %s" % (keyword, raw[keyword - 1]))
            elif found.group(0) == "}":
                awaiting = typedefs.pop(depth, None)
                depth -= 1
            elif awaiting:
                names = re.findall(IDENTIFIER, re.sub(r"[,\[].*$", "", statement))
                if names and (awaiting[1] or changed) and not re.search("_t_?$", names[-1]):
                    unsuffixed.append("line %d: %s" % (awaiting[0], raw[awaiting[0] - 1]))
                awaiting = None
            statement = ""
            first = 0
        statement = statement + " " + line[start:]
        if not first and statement.strip():
            first = number
    if not unsuffixed:
        return []
    return [c.deny(unsuffixed, "%s defines a concrete struct or class without '_t', or '_t_' when private - only templates\n" % c.path() +
                               "            stay bare, so a reader tells the two apart by the name alone:")]

check("concrete_types_carry_suffix", _concrete_types_carry_suffix, paths = C_SOURCES, exclude = ["python/*"], view = "raw",
      patterns = {"head": r"(struct|class)\s", "name": r"^\s*\}\s*[A-Za-z_]"})
example(rejects = "concrete_types_carry_suffix", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""struct dense_metal_heads_sink {
    int heads = 0;
};
"""))
example(rejects = "concrete_types_carry_suffix", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""struct dense_attend_record {
    int heads = 0;
};
"""))
example(rejects = "concrete_types_carry_suffix", path = "include/@project_include_prefix@/probe.metal", text = source_file("include/@project_include_prefix@/probe.metal", r"""struct attend_heads_arguments {
    uint heads;
};
"""))
example(accepts = "concrete_types_carry_suffix", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""struct dense_metal_attend_sink_t;

struct alignas(64) dense_metal_attend_sink_t final {
    int heads = 0;
};

template <typename scalar_type_>
struct attend_heads_rescoring {
    struct row_t {
        scalar_type_ score;
    };
};

struct attend_task_t {
    struct promise_type {};
    class iterator {};
};

enum class attend_stage_t { walking_k, rescoring_k };

inline struct dense_metal_attend_sink_t *attend_sink(void) { return nullptr; }
"""))
example(accepts = "concrete_types_carry_suffix", path = "c/@project_include_prefix@/probe.h", text = source_file("c/@project_include_prefix@/probe.h", r"""typedef struct probe_rows_t {
    int count;
} probe_rows_t;

typedef struct {
    int count;
} probe_columns_t;
"""))
example(rejects = "concrete_types_carry_suffix", path = "c/@project_include_prefix@/probe.h", text = source_file("c/@project_include_prefix@/probe.h", r"""typedef struct probe_rows_t {
    int count;
} probe_rows;
"""))

def _header_date(c):
    removed = {}
    added = {}
    for line in c.diff():
        if not "@date" in line:
            continue
        value = re.sub(r"^.*@date\s+", "", line, 1)
        if re.match(r"-[^-]", line):
            removed[value] = line
        elif re.match(r"\+[^+]", line):
            added[value] = True
    rewritten = [line for value, line in removed.items() if not value in added]
    if not rewritten:
        return []
    return [c.deny(rewritten, "%s rewrites the @date in its header - that is the creation date, and git holds the edits:" % c.path())]

check("header_date", _header_date, paths = C_SOURCES, view = "raw")
example(rejects = "header_date", path = "include/@project_include_prefix@/probe.h",
        head = source_file("include/@project_include_prefix@/probe.h", "int settled(void);\n"),
        text = source_file("include/@project_include_prefix@/probe.h", "int settled(void);\n").replace("January 1, 2026", "February 2, 2026"))

check("retval", paths = C_SOURCES, view = "raw", patterns = {"retval": r"@retval\b"},
      message = "{path} uses @retval - list the outcomes under @par Statuses: instead:")
example(rejects = "retval", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Probes a value.
 *  @retval zero on success.
 */
int probe(void);
"""))

check("deprecations", paths = C_SOURCES + ["*.rs"], view = "raw", patterns = {"deprecated": r"(?i)@deprecated|#\[deprecated"},
      message = "{path} adds a deprecation - remove the symbol instead, and say so in the commit:")
example(rejects = "deprecations", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/**
 *  @brief Probes a value.
 *  @param[in] value The value.
 *  @deprecated Use the other probe.
 */
int probe(int value);
"""))

check("rust_macros_absent", paths = ["*.rs"], view = "raw", patterns = {"macro": "macro_rules!"},
      message = "{path} adds a `macro_rules!`;\n" + "            write each impl out explicitly instead:")
example(rejects = "rust_macros_absent", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""macro_rules! probe { () => {} }
"""))

def _cmake_variable_written_once(c):
    lines = c.lines()
    mutated = []
    loops = 0
    for number in c.hit_lines(["foreach", "endforeach", "mutation"]):
        line = re.sub("#.*", "", lines[number - 1], 1)
        if c.has("foreach", number):
            loops += 1
        if c.has("endforeach", number):
            loops -= 1
        if not c.is_added(number) or (loops > 0 and re.match(r"\s*list\s*\(\s*APPEND\s", line)):
            continue
        entry = "%d:%s" % (number, line)
        listed = re.match(r"[0-9]+:\s*list\s*\(\s*(APPEND|PREPEND|INSERT|REMOVE_ITEM|REMOVE_AT|REMOVE_DUPLICATES|TRANSFORM|FILTER)\s", entry)
        assigned = re.match(r"[0-9]+:\s*set\s*\(\s*([A-Za-z0-9_]+)\s", entry)
        if not listed and not (assigned and "${" + assigned.group(1) + "}" in entry[assigned.end():]):
            continue
        if re.search(r"list\s*\(\s*TRANSFORM\s.*\sOUTPUT_VARIABLE\s", entry):
            continue
        mutated.append(entry)
    if not mutated:
        return []
    return [c.deny(mutated, "%s mutates a variable after defining it;\n" % c.path() +
                            "            define it once, and select per-configuration items with generator expressions:")]

check("cmake_variable_written_once", _cmake_variable_written_once, paths = ["CMakeLists.txt", "*.cmake"], view = "raw",
      patterns = {"foreach": r"^\s*foreach\s*\(", "endforeach": r"^\s*endforeach\s*\(", "mutation": r"^\s*(list|set)\s*\("})
example(rejects = "cmake_variable_written_once", path = "CMakeLists.txt", text = source_file("CMakeLists.txt", r"""list(APPEND probe_sources_ probe.c)
"""))

def _cmake_conventions(c):
    prefix = c.setting("project_include_prefix")
    siblings = "|".join(c.setting("sibling_projects")).upper()
    published = c.setting("cmake_published_variables") + c.setting("cmake_third_party_variables")
    order = []
    messages = {}
    found = {}

    def hit(rule, message, first, opening):
        if not rule in messages:
            order.append(rule)
            messages[rule] = message
            found[rule] = []
        found[rule].append("%d: %s" % (first, opening))

    def judge(code, bare, first, opening):
        name = re.search(IDENTIFIER, bare).group(0).lower()
        arguments = bare[bare.find("(") + 1:]
        arguments = re.sub(r"^\s+", "", re.sub(r"\)\s*$", "", arguments, 1), 1)
        tokens = re.split(r"\s+", arguments) if arguments else []
        leading = tokens[0] if tokens else ""
        if "${${" in code:
            hit("indirect", "reads a name through `${${`; return through an output parameter", first, opening)
        if name == "macro":
            hit("macro", "defines a `macro()`; write a `function()`", first, opening)
        if name == "cmake_parse_arguments" and not re.match(r"PARSE_ARGV\s+[0-9]+\s+arg( |$)", arguments):
            hit("parse", "parses arguments other than through `PARSE_ARGV <n> arg`", first, opening)
        if name == "function" and (not leading.startswith(prefix + "_") or leading.endswith("_")):
            hit("function", "names a function without the `" + prefix + "_` prefix or with a trailing `_`", first, opening)
        if name == "foreach" and not leading.endswith("_"):
            hit("foreach", "names a loop variable without a trailing `_`", first, opening)
        if name != "set" or re.match(r"(\$|ENV\{)", leading):
            return
        cached = "CACHE" in tokens[1:]
        if cached and "FORCE" in tokens[1:]:
            hit("force", "forces a cache entry, which is written once", first, opening)
        if cached:
            return
        if re.fullmatch(r"[a-z_](.*[^_])?", leading):
            hit("lowercase", "sets a lowercase local without a trailing `_`", first, opening)
        if re.match("[A-Z]", leading) and not re.match("(CMAKE|" + siblings + ")_", leading) and not leading in published:
            hit("uppercase", "sets an uppercase name outside CMake, the siblings, and the published and third-party lists", first, opening)

    quoted = False
    depth = 0
    statement_open = False
    first = 0
    opening = ""
    code = ""
    bare = ""
    touched = False
    for number, line in enumerate(c.lines(), 1):
        # A line with no quote that opens no call leaves the quoting as it was and only resets the depth.
        if not statement_open and not c.has("relevant", number):
            depth = 0
            continue
        line_code = ""
        line_bare = ""
        skip = False
        for position in range(len(line)):
            if skip:
                skip = False
                continue
            character = line[position]
            if character == "\\":
                line_code += line[position:position + 2]
                if not quoted:
                    line_bare += line[position:position + 2]
                skip = True
                continue
            if character == "\"":
                quoted = not quoted
            elif character == "#" and not quoted:
                break
            elif character == "(" and not quoted:
                depth += 1
            elif character == ")" and not quoted:
                depth -= 1
            line_code += character
            if not quoted or character == "\"":
                line_bare += character
        if not statement_open:
            if not re.match(r"\s*" + IDENTIFIER + r"\s*\(", line_bare):
                depth = 0
                continue
            statement_open = True
            first = number
            opening = line
            code = ""
            bare = ""
            touched = False
        code = code + " " + line_code
        bare = bare + " " + line_bare
        touched = touched or c.is_added(number)
        if depth <= 0:
            if touched:
                judge(code, bare, first, opening)
            statement_open = False
            depth = 0
    if not order:
        return []
    evidence = found[order[0]][:5]
    for rule in order[1:]:
        evidence.append("pre-commit: %s %s:" % (c.path(), messages[rule]))
        evidence.extend(found[rule][:5])
    return [c.deny(evidence, "%s %s:" % (c.path(), messages[order[0]]))]

check("cmake_conventions", _cmake_conventions, paths = CMAKE_FILES, view = "raw", when = "always",
      patterns = {"relevant": "\"|^\\s*" + IDENTIFIER + r"\s*\("})
example(rejects = "cmake_conventions", path = "cmake/probe.cmake", text = r"""cmake_parse_arguments(probe "" "OUTPUT" "" ${ARGN})
""")
example(accepts = "cmake_conventions", path = "cmake/probe.cmake", text = r"""cmake_parse_arguments(
    PARSE_ARGV 1 arg "" "OUTPUT" ""
)
""")
example(rejects = "cmake_conventions", path = "cmake/probe.cmake", text = r"""macro(probe_sources)
endmacro ()
""")
example(rejects = "cmake_conventions", path = "cmake/probe.cmake", text = r"""function(add_probe target_)
endfunction ()
""")
example(accepts = "cmake_conventions", path = "cmake/probe.cmake", text = r"""# A macro() would leak its locals into the caller.
function(@project_include_prefix@_add_probe target_)
endfunction ()
""")
example(rejects = "cmake_conventions", path = "cmake/probe.cmake", text = r"""foreach (tier IN ITEMS haswell skylake)
endforeach ()
""")
example(rejects = "cmake_conventions", path = "cmake/probe.cmake", text = r"""set(probe_sources probe.c)
""")
example(accepts = "cmake_conventions", path = "cmake/probe.cmake", text = r"""set(probe_target_haswell_compiles 1
    CACHE INTERNAL "Whether the compiler targets Haswell"
)
""")
example(rejects = "cmake_conventions", path = "cmake/probe.cmake", text = r"""set(PROBE_SOURCES probe.c)
""")
example(rejects = "cmake_conventions", path = "cmake/probe.cmake", text = r"""set(PROBE_LEVEL 1 CACHE STRING "Probe level" FORCE)
""")
example(accepts = "cmake_conventions", path = "cmake/probe.cmake", text = r"""set(PROBE_LEVEL 1 CACHE STRING "Probe level")
""")
example(rejects = "cmake_conventions", path = "cmake/probe.cmake", text = r"""set(probe_value_ "${${probe_name_}}")
""")
example(accepts = "cmake_conventions", path = "cmake/probe.cmake", text = r"""set(${output_} "${probe_value_}" PARENT_SCOPE)
""")
example(accepts = "cmake_conventions", path = "cmake/probe.cmake", text = "set(CMAKE_CXX_STANDARD 17)\nset(STRINGZILLA_BUILD_TEST OFF)\n",
        settings = {"sibling_projects": ["stringzilla"]})

check("cmake_rpath_derived", paths = ["CMakeLists.txt", "*.cmake"], view = "raw",
      patterns = {"rpath": r"^[^#]*(BUILD_RPATH|INSTALL_RPATH|BUILD_WITH_INSTALL_RPATH|-Wl,-rpath)"},
      message = "{path} builds an RPATH by hand;\n" + "            link the library by its full path and let CMake derive the RPATH:")
example(rejects = "cmake_rpath_derived", path = "CMakeLists.txt", text = source_file("CMakeLists.txt", r"""set_target_properties(probe PROPERTIES INSTALL_RPATH "$ORIGIN")
"""))
example(accepts = "cmake_rpath_derived", path = "CMakeLists.txt", text = source_file("CMakeLists.txt", r"""# A variable is written once; never list(APPEND ...) it.
set(probe_sources_ probe.c)
"""))
example(accepts = "cmake_rpath_derived", path = "CMakeLists.txt", text = source_file("CMakeLists.txt", r"""set(probe_definitions_ "")
foreach (probe_tier_ IN ITEMS haswell skylake)
    list(APPEND probe_definitions_ "PROBE_${probe_tier_}=1")
endforeach ()
"""))

def _harness_namespace_matches_directory(c):
    path = c.path()
    raw = c.lines()
    if path.endswith(".h") and not any([re.search(r"(^|[^A-Za-z0-9_])(namespace|template|class)\s", line) for line in raw]):
        return []
    expected = (c.setting("project_namespace") + "::" + path.rpartition("/")[0]).replace("/", "::")
    if path.endswith((".hpp", ".cuh")) and not any([re.search("^namespace " + expected + r" \{", line) for line in raw]):
        return [c.deny(None, "%s does not open `namespace %s {` in one piece;\n" % (path, expected) +
                             "            spell the namespace its directory names on a single line")]
    foreign = []
    continued = False
    depth = 0
    opened = 0
    for number, line in enumerate(c.lines(view = "code"), 1):
        if continued or re.match(r"\s*#", line):
            continued = line.endswith("\\")
            continue
        code = _without_strings(line)
        opener = re.search(r"(^|[^A-Za-z0-9_])namespace(\s+[A-Za-z_][A-Za-z0-9_:]*)?\s*\{", code) if depth == 0 else None
        if opener:
            name = re.sub(r"\s*\{$", "", re.sub(r"^.*namespace\s*", "", opener.group(0), 1), 1)
            opened += 1
            if name != expected and not (name == "std" or expected.startswith(name + "::")):
                foreign.append("line %d: namespace %s" % (number, name or "<anonymous>"))
        depth += code.count("{") - code.count("}")
    if not opened:
        foreign.append("no namespace at all")
    if not foreign:
        return []
    return [c.deny(foreign, "%s opens a file-scope namespace other than `%s`;\n" % (path, expected) +
                            "            wrap its contents in the namespace its directory names, and open no other:")]

check("harness_namespace_matches_directory", _harness_namespace_matches_directory,
      paths = within(["test", "bench"], [".hpp", ".cuh", ".h"]), view = "raw")
example(rejects = "harness_namespace_matches_directory", path = "bench/probe.hpp", text = source_file("bench/probe.hpp", r"""namespace ${project_namespace%%::*} {}
"""))
example(rejects = "harness_namespace_matches_directory", path = "bench/probe.hpp", text = source_file("bench/probe.hpp", r"""namespace @project_namespace@::bench {
} // namespace @project_namespace@::bench
namespace @sibling_projects@ {}
"""))
example(accepts = "harness_namespace_matches_directory", path = "bench/probe.hpp", text = source_file("bench/probe.hpp", r"""namespace @project_namespace@::bench {
/* A comment naming namespace other { never opens a scope. */
int probe();
} // namespace @project_namespace@::bench
"""))
example(accepts = "harness_namespace_matches_directory", path = "bench/probe.hpp", text = source_file("bench/probe.hpp", r"""namespace @project_namespace@::bench {
struct key_t {};
} // namespace @project_namespace@::bench

/*  Hashes for the fixture key, so the collection can shard it. */
namespace @project_namespace@ {
template <typename type_>
struct hash;
template <>
struct hash<bench::key_t> {};
} // namespace @project_namespace@
"""))

check("region_label_plain", paths = C_SOURCES, view = "raw", unless = ["plain"],
      patterns = {"region": r"#pragma (region|endregion)\s+[^\s]", "plain": r"#pragma (region|endregion)\s+[A-Za-z0-9_]+(\s+[A-Za-z0-9_]+)*\s*$"},
      message = "{path} punctuates a '#pragma region' name, which clang-format reflows until the region\n" +
                "            and its endregion stop pairing; use words and spaces only:")
example(rejects = "region_label_plain", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""#pragma region Probes: Hash
inline int first() { return 1; }
inline int second() { return 2; }
inline int third() { return 3; }
inline int fourth() { return 4; }
inline int fifth() { return 5; }
inline int sixth() { return 6; }
inline int seventh() { return 7; }
inline int eighth() { return 8; }
inline int ninth() { return 9; }
inline int tenth() { return 10; }
inline int eleventh() { return 11; }
inline int twelfth() { return 12; }
inline int thirteenth() { return 13; }
inline int fourteenth() { return 14; }
inline int fifteenth() { return 15; }
inline int sixteenth() { return 16; }
inline int seventeenth() { return 17; }
inline int eighteenth() { return 18; }
inline int nineteenth() { return 19; }
inline int twentieth() { return 20; }
inline int twenty_first() { return 21; }
inline int twenty_second() { return 22; }
inline int twenty_third() { return 23; }
inline int twenty_fourth() { return 24; }
inline int twenty_fifth() { return 25; }
inline int twenty_sixth() { return 26; }
inline int twenty_seventh() { return 27; }
inline int twenty_eighth() { return 28; }
inline int twenty_ninth() { return 29; }
inline int thirtieth() { return 30; }
#pragma endregion Probes: Hash
"""))

check("regions_not_pragma_mark", paths = C_SOURCES, view = "raw", patterns = {"mark": "#pragma mark"},
      message = "{path} uses '#pragma mark'; write '#pragma region <Name>':")
example(rejects = "regions_not_pragma_mark", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""#pragma mark Probes
"""))

def _string_fragments_one_per_line(c):
    raw = c.lines()
    fragments = ["+" + raw[line - 1] for line in added_hit_lines(c, ["fragments"]) if not c.has("slashes", line)]
    if not fragments:
        return []
    return [c.deny(fragments, "%s leaves two string-literal fragments on one line; put each fragment on its own line,\n" % c.path() +
                              "            or pin a deliberate split with a trailing // naming why:")]

check("string_fragments_one_per_line", _string_fragments_one_per_line, paths = C_SOURCES, view = "prose",
      patterns = {"fragments": r'"\s*"\s+"', "slashes": "//"})
example(rejects = "string_fragments_one_per_line", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""inline char const *probe() { return "first" "second"; }
"""))
example(accepts = "string_fragments_one_per_line", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""inline char const *probe() {
    return R"json([
{"doc": {"": 0, " ": 7}}
])json";
}
"""))
example(accepts = "string_fragments_one_per_line", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""static char const *const probe_names[] = {"first", "second",   "third"};
"""))

def _calls_memcpy_unqualified(line):
    """Whether a line calls `memcpy` unqualified, rather than through `std::` or as a declaration of that name."""
    rest = line
    for _ in range(len(line)):
        found = re.search(r"(^|[^:A-Za-z0-9_])memcpy\s*\(", rest)
        if not found:
            return False
        lead = "" if found.group(0).startswith("memcpy") else rest[:found.start() + 1]
        rest = rest[found.end():]
        lead = re.sub(r"[\s*&]+$", "", lead, 1)
        word = re.search(r"[A-Za-z0-9_]+$", lead)
        word = word.group(0) if word else ""
        if lead.endswith(">") or (word != "" and not re.fullmatch("return|else|do|case|throw|co_return|co_yield|co_await", word)):
            continue
        return True
    return False

def _memcpy_qualified(c):
    lines = c.lines()
    copies = [line for line in added_hit_lines(c, ["memcpy"]) if not c.has("comment", line) and _calls_memcpy_unqualified(lines[line - 1])]
    if not copies:
        return []
    return [c.deny(copies, "%s calls unqualified memcpy; write std::memcpy for a genuine byte copy, or prefer\n" % c.path() +
                           "            assignment or std::bit_cast where the types should survive:")]

check("memcpy_qualified", _memcpy_qualified, paths = ["*.hpp", "*.cpp", "*.cc"], view = "raw", patterns = {"memcpy": "memcpy", "comment": COMMENT_LINE})
example(rejects = "memcpy_qualified", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""inline void probe(void *to, void const *from) { memcpy(to, from, 8); }
"""))
example(rejects = "memcpy_qualified", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""inline void *probe(void *to, void const *from) { return memcpy(to, from, 8); }
"""))
example(accepts = "memcpy_qualified", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""inline void *memcpy(void *to, void const *from) noexcept;
inline void *memcpy(void *to, void const *from) noexcept { return std::memcpy(to, from, 8); }
"""))

def _platform_identity_once(c):
    if c.path() in c.setting("identity_headers") or c.path().startswith("probes/"):
        return []
    names = ["__linux__", "__APPLE__", "_WIN32", "_WIN64", "WIN32", "__FreeBSD__", "__CYGWIN__", "__ANDROID__", "__wasi__",
             "__EMSCRIPTEN__", "__MACH__"] + c.setting("platform_predefines_refused")
    lines = c.lines(view = "code")
    pattern = "(^|[^A-Za-z0-9_])(" + "|".join(names) + ")([^A-Za-z0-9_]|$)"
    raw = ["line %d: %s" % (line, lines[line - 1]) for line in c.added() if line <= len(lines) and re.search(pattern, lines[line - 1])]
    if not raw:
        return []
    return [c.deny(raw, "%s reads a raw platform predefine; test the %s_OS_*_\n" % (c.path(), c.setting("macro_prefix")) +
                        "            identity %s derives:" % " ".join(c.setting("identity_headers")))]

check("platform_identity_once", _platform_identity_once, paths = C_SOURCES, view = "raw")
example(rejects = "platform_identity_once", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""#if defined(__linux__)
static int probe(void) { return 1; }
#endif
"""))
example(accepts = "platform_identity_once", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 13
static int probe(void) { return 1; }
#endif
"""))
example(accepts = "platform_identity_once", path = "c/probe/identity.h", text = source_file("c/probe/identity.h", r"""#if defined(__FreeBSD__)
#define @macro_prefix@_OS_PROBE_ 1
#else
#define @macro_prefix@_OS_PROBE_ 0
#endif
"""), settings = {"identity_headers": ["c/probe/identity.h"]})

def _switches_tested_by_value(c):
    switches = c.setting("macro_prefix") + "_((OS|ARCH|HAS|WITH|ALLOW|TARGET)_|DEBUG([^A-Za-z0-9_]|$))"
    pattern = r"(^|[^A-Za-z0-9_])defined\s*[(]?\s*" + switches + r"|#\s*ifdef\s+" + switches
    defaulted = r"!\s*defined\s*[(]?\s*" + switches
    lines = c.lines(view = "code")
    tested = []
    held = ""
    number = 0
    for _ in range(len(lines)):
        if number >= len(lines):
            break
        number += 1
        first = number
        fresh = c.is_added(number)
        text = lines[number - 1]
        for _ in range(len(lines)):
            if not c.has("continued", number) or number >= len(lines):
                break
            number += 1
            if c.is_added(number):
                fresh = True
            text = re.sub(r"\\\s*$", " ", text, 1) + lines[number - 1]
        if c.has("blank", first) if first == number else re.match(r"\s*$", text) != None:
            continue
        if c.has("error", first) if first == number else re.match(r"\s*#\s*error", text) != None:
            held = ""
            continue
        if held != "":
            tested.append(held)
        held = ""
        if fresh and re.search(pattern, re.sub(defaulted, "", text)):
            held = "line %d: %s" % (first, text)
    if held != "":
        tested.append(held)
    if not tested:
        return []
    return [c.deny(tested, "%s tests a %s_ switch with defined or #ifdef, which is true at 0 too; test it with #if:" % (c.path(), c.setting("macro_prefix")))]

check("switches_tested_by_value", _switches_tested_by_value, paths = C_SOURCES, view = "code", when = "always",
      patterns = {"continued": r"\\\s*$", "blank": r"^\s*$", "error": r"^\s*#\s*error"})
example(rejects = "switches_tested_by_value", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""#if defined(@macro_prefix@_WITH_PROBE)
static int probe(void) { return 1; }
#endif
"""))
example(accepts = "switches_tested_by_value", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""#if defined(@macro_prefix@_OS_PROBE_) || \\
    defined(@macro_prefix@_ARCH_PROBE_)
#error "@macro_prefix@_OS_PROBE_ is identity, derived from the compiler"
#endif
#if !defined(@macro_prefix@_WITH_PROBE)
#define @macro_prefix@_WITH_PROBE 0
#endif
#if @macro_prefix@_WITH_PROBE
static int probe(void) { return 1; }
#endif
"""))

def _macro_families(c):
    family = "(^|[^A-Za-z0-9_]|-D)" + c.setting("macro_prefix") + "_(USE|IS|ON|DETECT|DEFINED|AVOID)_"
    lines = c.lines()
    outside = [line for line in added_hit_lines(c, ["family"]) if re.search(family, lines[line - 1])]
    if not outside:
        return []
    return [c.deny(outside, "%s names a macro family outside the vocabulary; use a _WITH_, _ALLOW_ or _TARGET_ switch,\n" % c.path() +
                            "            or an _OS_, _ARCH_ or _HAS_ fact:")]

check("macro_families", _macro_families, paths = C_SOURCES + ["CMakeLists.txt", "*.cmake"], view = "raw",
      patterns = {"family": "_(USE|IS|ON|DETECT|DEFINED|AVOID)_"})
example(rejects = "macro_families", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""#if @macro_prefix@_USE_PROBE
static int probe(void) { return 1; }
#endif
"""))
example(accepts = "macro_families", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""#if @macro_prefix@_WITH_PROBE && @macro_prefix@_HAS_PROBE_
static int probe(void) { return 1; }
#endif
"""))

def _minmax_uses_helpers(c):
    lines = blank(c.lines(view = "code"), "literals")
    rolled = ["line %d: %s" % (line, lines[line - 1]) for line in added_hit_lines(c, ["minmax"])
              if re.search(r"(^|[^A-Za-z0-9_])(min|max)\s*\(|std::(min|max)([^A-Za-z0-9_]|$)", lines[line - 1])]
    if not rolled:
        return []
    return [c.deny(rolled, "%s calls min or max, which <windows.h> defines as macros; write %s,\n" % (c.path(), c.setting("minmax_helpers")) +
                           "            or parenthesize a member as (std::numeric_limits<type>::max)():")]

check("minmax_uses_helpers", _minmax_uses_helpers, paths = C_FAMILY, view = "code", patterns = {"minmax": "min|max"})
example(rejects = "minmax_uses_helpers", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""static inline int probe(int count, int size) noexcept { return std::max(count, size); }
"""))
example(rejects = "minmax_uses_helpers", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""static inline int probe(int count, int size) noexcept { return (std::min)(count, size); }
"""))
example(rejects = "minmax_uses_helpers", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""static int probe() noexcept { return std::numeric_limits<int>::max(); }
"""))
example(rejects = "minmax_uses_helpers", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""template <typename range_type_>
inline int probe(range_type_ const &range) noexcept { return range.min(); }
"""))
example(accepts = "minmax_uses_helpers", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""/** The larger of @p count and @p size, like <tt>std::max(count, size)</tt>, below the int maximum. */
static inline int probe(int count, int size) noexcept {
    char const *label = "max(count, size)";
    return label ? max_of(count, size) - (std::numeric_limits<int>::max)() - std::numeric_limits<int>::lowest() : 0;
}
"""))

def _windows_header_hygiene(c):
    verdicts = []
    defined = [hit.line for hit in c.hits("define")]
    if defined:
        verdicts.append(c.deny(defined, "%s defines NOMINMAX or WIN32_LEAN_AND_MEAN; spell no min or max and\n" % c.path() +
                                        "            include <winsock2.h> before <windows.h> instead:"))
    lines = c.lines(view = "code")
    unguarded = []
    winsock = False
    for number in c.hit_lines(["winsock", "windows_include"]):
        winsock = winsock or c.has("winsock", number)
        if c.is_added(number) and not winsock and c.has("windows_include", number):
            unguarded.append("line %d: %s" % (number, lines[number - 1]))
    if unguarded:
        verdicts.append(c.deny(unguarded, "%s includes <windows.h> before <winsock2.h>, which drags in Winsock 1.1; include <winsock2.h> first:" % c.path()))
    return verdicts

check("windows_header_hygiene", _windows_header_hygiene, paths = C_FAMILY, view = "code",
      patterns = {"define": r"^\s*#\s*define\s+(NOMINMAX|WIN32_LEAN_AND_MEAN)([^A-Za-z0-9_]|$)",
                  "winsock": r'(?i)^\s*#\s*include\s*[<"]winsock2\.h[>"]', "windows_include": r'(?i)^\s*#\s*include\s*[<"]windows\.h[>"]'})
example(rejects = "windows_header_hygiene", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""#define NOMINMAX
int probe();
"""))
example(rejects = "windows_header_hygiene", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""#if @macro_prefix@_OS_WINDOWS_
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <windows.h>
#endif
int probe() { return 0; }
"""))
example(rejects = "windows_header_hygiene", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""#if @macro_prefix@_OS_WINDOWS_
#include <windows.h>
#include <winsock2.h>
#endif
int probe() { return 0; }
"""))
example(accepts = "windows_header_hygiene", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""/*  Never a bare #include <windows.h> ahead of winsock2. */
#if @macro_prefix@_OS_WINDOWS_
#include <winsock2.h>
#include <windows.h>
#endif
int probe();
"""))

def _device_bit_intrinsics(c):
    helpers = c.setting("device_bit_helpers_path")
    if c.path() == helpers:
        return []
    lines = blank(c.lines(view = "code"), "literals")
    spelled = ["line %d: %s" % (line, lines[line - 1]) for line in added_hit_lines(c, ["intrinsic"])
               if re.search(r"(^|[^A-Za-z0-9_])__(clz|clzll|ffs|ffsll|popc|popcll|brev|brevll)\s*\(", lines[line - 1])]
    if not spelled:
        return []
    return [c.deny(spelled, "%s calls a device bit intrinsic; call its helper in %s:" % (c.path(), helpers or "a device header"))]

check("device_bit_intrinsics", _device_bit_intrinsics, paths = ["*.cu", "*.cuh", "*.hip"], view = "code",
      patterns = {"intrinsic": "__(clz|ffs|popc|brev)"})
example(rejects = "device_bit_intrinsics", path = "test/probe.cu", text = source_file("test/probe.cu", r"""static __device__ unsigned probe_simt_(unsigned word) { return __popc(word); }
"""))

# The lowercase macros of the Windows SDK, verbatim from an MSVC dump of `<winsock2.h>`, `<ws2tcpip.h>`,
# `<windows.h>`, `<mswsock.h>`, `<iphlpapi.h>` and `<winternl.h>`. Regenerate it per SDK from a unit including
# those six, with `cl /std:c++20 /Zc:preprocessor /EP /d1PP unit.cpp`, piped through
# `sed -En 's/^[[:space:]]*#[[:space:]]*define[[:space:]]+([a-z][a-z0-9_]*)([[:space:](]|$).*/\1/p' | LC_ALL=C sort -u`.
WINDOWS_LOWERCASE_MACROS = """
abnormal_termination boolean_array_from_ndr boolean_from_ndr byte_array_from_ndr byte_from_ndr cdecl chx1 chx10
chx11 chx12 chx13 chx14 chx15 chx16 chx2 chx3 chx4 chx5 chx6 chx7 chx8 chx9 cmb1 cmb10 cmb11 cmb12 cmb13 cmb14
cmb15 cmb16 cmb2 cmb3 cmb4 cmb5 cmb6 cmb7 cmb8 cmb9 ctl1 edt1 edt10 edt11 edt12 edt13 edt14 edt15 edt16 edt2
edt3 edt4 edt5 edt6 edt7 edt8 edt9 environ errno exception_code exception_info far frm1 frm2 frm3 frm4
gai_strerror grp1 grp2 grp3 grp4 h_addr h_errno hyper ico1 ico2 ico3 ico4 in_addr6 interface isascii iscsym
iscsymf lst1 lst10 lst11 lst12 lst13 lst14 lst15 lst16 lst2 lst3 lst4 lst5 lst6 lst7 lst8 lst9 lstrcat lstrcmp
lstrcmpi lstrcpy lstrcpyn lstrlen max midl_user_allocate midl_user_free min near offsetof onexit_t pascal psh1
psh10 psh11 psh12 psh13 psh14 psh15 psh16 psh2 psh3 psh4 psh5 psh6 psh7 psh8 psh9 rad1 rad10 rad11 rad12 rad13
rad14 rad15 rad16 rad2 rad3 rad4 rad5 rad6 rad7 rad8 rad9 rct1 rct2 rct3 rct4 rpc_binding_handle_t
rpc_binding_vector_t s6_addr s6_bytes s6_words s_addr s_host s_imp s_impno s_lh s_net scr1 scr2 scr3 scr4 scr5
scr6 scr7 scr8 small small_array_from_ndr small_from_ndr small_from_ndr_temp stc1 stc10 stc11 stc12 stc13 stc14
stc15 stc16 stc17 stc18 stc19 stc2 stc20 stc21 stc22 stc23 stc24 stc25 stc26 stc27 stc28 stc29 stc3 stc30 stc31
stc32 stc4 stc5 stc6 stc7 stc8 stc9 sys_errlist sys_nerr timerclear timercmp timerisset toascii ua_lstrcmp
ua_lstrcmpi ua_lstrlen ua_tcscpy ua_tcscpy_s uuid_t uuid_vector_t va_arg va_copy va_end va_start wcswcs
wsprintf wvsprintf""".split()
WINDOWS_MACROS_SPARED = "errno offsetof va_arg va_copy va_end va_start s_addr s6_addr s6_bytes s6_words min max".split()
OBJECT_MACROS_ELSEWHERE = ["linux", "unix", "i386", "nil", "Nil"]
CALL_MACROS_ELSEWHERE = ["major", "minor", "makedev", "howmany", "roundup", "powerof2", "setbit", "clrbit", "isset", "isclr"]

def _windows_macro_names(c):
    caught = []
    lines = blank(c.lines(view = "code"), "literals")
    for number in added_hit_lines(c, ["macro"]):
        if re.match(r"\s*#\s*include", lines[number - 1]):
            continue
        line = lines[number - 1]
        for found in re.finditer(IDENTIFIER, line):
            word = found.group(0)
            if word in WINDOWS_MACRO_NAMES or (word in CALL_MACROS_ELSEWHERE and re.match(r"\s*\(", line[found.end():])):
                caught.append("line %d: %s, in %s" % (number, word, line))
    if not caught:
        return []
    return [c.deny(caught, "%s names an identifier a system header defines as a macro; rename it to say what it holds,\n" % c.path() +
                           "            and spell uuid_t as uuid128_t:")]

WINDOWS_MACRO_NAMES = {name: True for name in WINDOWS_LOWERCASE_MACROS + OBJECT_MACROS_ELSEWHERE if name not in WINDOWS_MACROS_SPARED}

check("windows_macro_names", _windows_macro_names, paths = C_FAMILY, view = "code",
      patterns = {"macro": "(^|[^A-Za-z0-9_])(" + "|".join(sorted(WINDOWS_MACRO_NAMES.keys()) + CALL_MACROS_ELSEWHERE) + ")([^A-Za-z0-9_]|$)"})
example(rejects = "windows_macro_names", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline int probe(int large) noexcept {
    int small = large / 2;
    return small;
}
"""))
example(rejects = "windows_macro_names", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline int probe(int backend) noexcept {
    int const linux = 1;
    return backend == linux ? 0 : backend;
}
"""))
example(rejects = "windows_macro_names", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline unsigned probe(unsigned sentinel) noexcept {
    unsigned const nil = ~0u;
    return sentinel == nil ? 0u : sentinel;
}
"""))
example(rejects = "windows_macro_names", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline unsigned probe(unsigned device) noexcept { return major(device); }
"""))
example(accepts = "windows_macro_names", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""#include <linux/fs.h>
struct version_t {
    int major, minor;
};
inline int probe(version_t version, int linux_uring) noexcept { return version.major + version.minor + linux_uring; }
"""))
example(rejects = "windows_macro_names", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""struct uuid_t {
    unsigned char octets[16];
};
"""))
example(accepts = "windows_macro_names", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""/** Returns @c errno, which is never small, through an interface named in prose only. */
inline int probe(int smaller) noexcept {
    char const *label = "small interface";
    return label ? errno + smaller + int(offsetof(probe_t, field)) : 0;
}
"""))

check("iterator_debug_level", paths = C_FAMILY, view = "code", patterns = {"define": r"^\s*#\s*define\s+_ITERATOR_DEBUG_LEVEL([^A-Za-z0-9_]|$)"},
      message = "{path} defines _ITERATOR_DEBUG_LEVEL, which must match across every object; leave it to /MD or /MDd:")
example(rejects = "iterator_debug_level", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""#define _ITERATOR_DEBUG_LEVEL 0
int probe() { return 0; }
"""))
example(accepts = "iterator_debug_level", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""#if defined(_ITERATOR_DEBUG_LEVEL) && _ITERATOR_DEBUG_LEVEL > 0
int probe() { return 1; }
#endif
"""))

check("function_like_macros", paths = C_SOURCES, view = "code", patterns = {"define": r"^\s*#\s*define\s+[A-Z][A-Z0-9_]*\("},
      message = "{path} defines a function-like ALL_CAPS macro; write a helper function or the expansion out,\n" +
                "            or name a file-local generator snake_case_ and #undef it after use:")
example(rejects = "function_like_macros", path = "test/probe.c", text = source_file("test/probe.c", r"""#define PROBE_TWICE(value) ((value) * 2)
"""))
example(accepts = "function_like_macros", path = "test/probe.c", text = source_file("test/probe.c", r"""#define PROBE_LIMIT 64
#define expect_(condition) expect_at((condition), __FILE__, __LINE__, #condition)
#undef expect_
"""))

check("path_hops", paths = C_SOURCES + ["*.rs"], view = "raw",
      patterns = {"hop": r'^\s*#\s*include\s*"([^"]*/)?\.\./|#\[path\s*=\s*"([^"]*/)?\.\.|include_(str|bytes)!\("\.\.'},
      message = "{path} reaches a file through a parent-directory hop; add its folder to the target's include\n" +
                "            directories, or read the value through Cargo, as env!(\"CARGO_PKG_VERSION\") does:")
example(rejects = "path_hops", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""const VERSION: &str = include_str!("../VERSION");
"""))
example(accepts = "path_hops", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""const VERSION: &str = env!("CARGO_PKG_VERSION");
"""))
example(accepts = "path_hops", path = "rust/testing.rs", text = r"""#![allow(dead_code, reason = "the Shared Testing region is the same in every sibling library, used or not")]
//! Helpers the crate's tests share.
//!
//! File: rust/testing.rs
//! Author: Selftest
//! Date: January 1, 2026

const SETTINGS_PREFIX: &str = "PROBE_";
""")
example(accepts = "path_hops", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""#if @macro_prefix@_ARCH_CUDA_ + @macro_prefix@_ARCH_ROCM_ > 1
#error "A probe unit compiles for one vendor"
#endif
#if @macro_prefix@_ARCH_ROCM_
inline int probe_kind() noexcept { return 1; }
#endif
#if @macro_prefix@_ARCH_CUDA_
inline int probe_kind() noexcept { return 2; }
#endif
#if !@macro_prefix@_ARCH_CUDA_ && !@macro_prefix@_ARCH_ROCM_
inline int probe_kind() noexcept { return 0; }
#endif
"""))
example(rejects = "path_hops", path = "samples/nested/probe.cpp", text = source_file("samples/nested/probe.cpp", "#include <vector>\n\n#include \"../harness.h\"\n"),
        files = {"samples/harness.h": source_file("samples/harness.h", "int harness(void);\n")})

def _vendor_switches_independent(c):
    vendors = c.setting("gpu_vendor_switches")
    if not vendors:
        return []
    switch = r"!?\s*[A-Z][A-Z0-9]*_ARCH_(" + "|".join(vendors) + ")_"

    def read_vendors(text):
        first_vendor = ""
        asserted = []
        negated = []
        for found in re.finditer(switch, text):
            spelled = found.group(0)
            vendor = re.sub("^.*_ARCH_", "", spelled[:-1], 1)
            if first_vendor == "":
                first_vendor = vendor
            if spelled.startswith("!"):
                negated.append(vendor)
            else:
                asserted.append(vendor)
        beside = any([kept != dropped for kept in asserted for dropped in negated])
        return [first_vendor, beside]

    exclusive = []
    opened = {}
    depth = 0
    lines = c.lines(view = "code")
    for number in c.hit_lines("conditional"):
        line = lines[number - 1]
        if re.match(r"\s*#\s*if", line):
            first_vendor, beside = read_vendors(line)
            depth += 1
            opened[depth] = first_vendor
            if c.is_added(number) and beside:
                exclusive.append("line %d: %s" % (number, line))
        elif re.match(r"\s*#\s*elif", line):
            first_vendor, beside = read_vendors(line)
            outer = opened.get(depth, "")
            if c.is_added(number) and (beside or (first_vendor != "" and outer != "" and first_vendor != outer)):
                exclusive.append("line %d: %s" % (number, line))
        elif re.match(r"\s*#\s*endif", line):
            depth -= 1
    if not exclusive:
        return []
    return [c.deny(exclusive, "%s makes GPU vendors exclude each other; write one #if per vendor, and an #error where the\n" % c.path() +
                              "            unit assumes a single vendor:")]

check("vendor_switches_independent", _vendor_switches_independent, paths = C_SOURCES,
      patterns = {"conditional": r"^\s*#\s*(if|elif|endif)"})
VENDOR_CHAIN = """#if @macro_prefix@_ARCH_ROCM_
inline int probe_kind() noexcept { return 1; }
#elif @macro_prefix@_ARCH_CUDA_
inline int probe_kind() noexcept { return 2; }
#endif
"""
example(rejects = "vendor_switches_independent", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", VENDOR_CHAIN),
        settings = {"gpu_vendor_switches": ["CUDA", "ROCM", "METAL"]})
example(accepts = "vendor_switches_independent", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", VENDOR_CHAIN),
        settings = {"gpu_vendor_switches": []})
example(rejects = "vendor_switches_independent", path = "tools/probe.hpp",
        text = source_file("tools/probe.hpp", "#if @macro_prefix@_ARCH_METAL_ && !@macro_prefix@_ARCH_CUDA_\ninline int probe_kind() noexcept { return 3; }\n#endif\n"),
        settings = {"gpu_vendor_switches": ["CUDA", "ROCM", "METAL"]})

def _blank_python_literals(lines):
    """Blanks `#` comments, docstrings and quoted strings of Python or Mojo lines to spaces, keeping columns."""
    blanked = []
    quotes = ""
    for line in lines:
        output = ""
        for _ in range(len(line) + 1):
            if line == "":
                break
            if quotes != "":
                closing = line.find(quotes)
                if closing < 0:
                    output += " " * len(line)
                    line = ""
                    break
                output += " " * (closing + 3)
                line = line[closing + 3:]
                quotes = ""
                continue
            found = re.search("\"\"\"|'''|\"([^\"\\\\]|\\\\.)*\"|'([^'\\\\]|\\\\.)*'|#", line)
            if not found:
                break
            token = found.group(0)
            output += line[:found.start()]
            line = line[found.end():]
            if token == "#":
                output += " " * (len(token) + len(line))
                line = ""
                break
            if token == "\"\"\"" or token == "'''":
                quotes = token
            output += " " * len(token)
        blanked.append(output + line)
    return blanked

def _added_code_without_literals(c):
    """The added lines, each behind a `+`, with comments, docstrings and string literals blanked in any language."""
    path = c.path()
    if path.endswith(tuple([pattern[1:] for pattern in C_COMMENTED])):
        lines = c.lines(view = "code")
        return [_without_strings("+" + lines[number - 1]) for number in c.added() if number <= len(lines)]
    if path.endswith((".py", ".pyi", ".mojo")):
        lines = _blank_python_literals(c.lines())
        return ["+" + lines[number - 1] for number in c.added() if number <= len(lines)]
    lines = blank(c.lines(), "comments")
    return [re.sub("`[^`]*`", "", _without_strings("+" + lines[number - 1])) for number in c.added() if number <= len(lines)]

def _self_repeat_access(c):
    kept = ["time", "glob", "datetime", "signal", "copy", "socket", "data"] + c.setting("self_repeat_words_kept")
    repeated = []
    for added in _added_code_without_literals(c):
        line = added[1:]
        offset = 0
        for _ in range(len(line)):
            found = re.search(r"[A-Za-z_][A-Za-z0-9_]*[ \t]*(\.|->)[ \t]*[A-Za-z_][A-Za-z0-9_]*", line[offset:])
            if not found:
                break
            start = offset + found.start()
            access = found.group(0)
            first = re.match(IDENTIFIER, access).group(0)
            second = re.sub(r"^.*(\.|->)[ \t]*", "", access, 1)
            offset = start + len(first)
            if re.search(r"(\.|->)$", re.sub(r"[ \t]+$", "", line[:start], 1)):
                continue
            if first != second or first in kept:
                continue
            repeated.append("    %s: %s" % (first, line))
            break
    if not repeated:
        return []
    return [c.deny(repeated, "%s names one word on both sides of a member access; name the outer variable after the wrapper,\n" % c.path() +
                             "            as request->call, or the member after what it holds, as call->kept:")]

check("self_repeat_access", _self_repeat_access, view = "raw", patterns = {"access": "[.>]"},
      paths = ["*.c", "*.h", "*.hpp", "*.cpp", "*.cc", "*.cxx", "*.cu", "*.cuh", "*.hip", "*.metal", "*.rs", "*.go", "*.py", "*.pyi",
               "*.mojo", "*.swift", "*.ts", "*.mts", "*.js", "*.mjs", "*.zig"])
example(rejects = "self_repeat_access", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""struct probe_call_t {
    int call;
};
struct probe_request_t {
    probe_call_t call;
};
int probe(probe_request_t const *call) noexcept { return call->call.call; }
"""))
example(rejects = "self_repeat_access", path = "golang/probe.go", text = source_file("golang/probe.go", r"""package probe

type call struct{ outcome int }
type callWithResult struct {
	call
	result *int
}

func probe(call *callWithResult) int { return call.call.outcome }
"""))
example(rejects = "self_repeat_access", path = "python/probe.c", text = source_file("python/probe.c", r"""typedef struct probe_call_t {
    int outcome;
} probe_call_t;
typedef struct probe_verb_t {
    probe_call_t call;
} probe_verb_t;
int probe(probe_verb_t *call) { return call->call.outcome; }
"""))
example(accepts = "self_repeat_access", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""struct probe_node_t {
    probe_node_t *next;
};
probe_node_t *probe(probe_node_t *node, char const **note) noexcept {
    // The old binding wrote call.call here
    *note = "call.call";
    return node->next->next;
}
"""))
example(accepts = "self_repeat_access", path = "python/probe.py", text = source_file("python/probe.py", "\"\"\"Times the call.call path.\"\"\"\n\nimport time\n\n\ndef probe():\n    return time.time()  # never call.call\n"))

def _words_of(token, acronyms):
    """Splits a name at its underscores and camelCase humps; with `acronyms`, also where a word follows an acronym."""
    split = ""
    for position in range(len(token)):
        character = token[position]
        before = token[position - 1] if position > 0 else ""
        after = token[position + 1] if position + 1 < len(token) else ""
        if re.match("[A-Z]", character) and (re.match("[a-z0-9]", before) or
                                             (acronyms and re.match("[A-Z]", before) and re.match("[a-z]", after))):
            split += "_"
        split += character
    return split.lower()

def _identifier_words(c):
    path = c.path()
    concepts = []
    if path.startswith(("include/", "src/", "c/", "cpp/")) and path.endswith(
        (".c", ".h", ".hpp", ".cpp", ".cc", ".cxx", ".cu", ".cuh", ".hip", ".metal")):
        concepts = c.setting("identifier_words_refused")
    owned = c.setting("ownership_words_refused")
    if not concepts and not owned:
        return []
    exempt = c.setting("identifier_words_exempt")

    def is_exempt(name):
        return any([name == entry or (entry.endswith("*") and name.startswith(entry[:-1])) for entry in exempt])

    vocabulary = []
    handover = []
    numbers = [number for number in c.added() if number <= len(c.lines())]
    if path.endswith(tuple([pattern[1:] for pattern in C_COMMENTED])):
        code = blank(c.lines(view = "code"), "literals")
        added_lines = [code[number - 1] for number in numbers]
    else:
        added_lines = [line[1:] for line in _added_code_without_literals(c)]
    for line in without_external_names(c, numbers, added_lines):
        reported = False
        for found in re.finditer(IDENTIFIER + "(::" + IDENTIFIER + ")*", line):
            qualified = found.group(0)
            if is_exempt(qualified):
                continue
            for token in qualified.split("::"):
                if is_exempt(token):
                    continue
                if any([part in concepts for part in token.lower().split("_")]):
                    vocabulary.append("    %s: %s" % (token, line))
                    reported = True
                    break
                if any([part in owned for part in (_words_of(token, True) + "_" + _words_of(token, False)).split("_")]):
                    handover.append("    %s: %s" % (token, line))
                    reported = True
                    break
            if reported:
                break
    verdicts = []
    if vocabulary:
        verdicts.append(c.deny(vocabulary, "%s names a concept by a refused word; the Vocabulary table in CONTRIBUTING.md names the word\n" % path +
                                           "            to use instead:"))
    if handover:
        verdicts.append(c.deny(handover, "%s names a thing by a hand-over word; name who owns it and until when it is valid,\n" % path +
                                         "            as caller_owned or valid_until_release do, never lend, borrow, loan or lease:"))
    return verdicts

check("identifier_words", _identifier_words, view = "raw",
      paths = ["*.c", "*.h", "*.hpp", "*.cpp", "*.cc", "*.cxx", "*.cu", "*.cuh", "*.hip", "*.metal", "*.rs", "*.go", "*.py", "*.pyi",
               "*.mojo", "*.swift", "*.ts", "*.mts", "*.js", "*.mjs", "*.cjs", "*.zig", "*.java", "*.kt", "*.cs", "*.m"])
example(accepts = "identifier_words", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline void probe(nk_cross_tile_arguments_t &arguments, std::size_t bytes) noexcept {
    arguments.cell_count = bytes / nk_cross_cell_bytes_k;
}
"""), settings = {"identifier_words_refused": ["cell"], "third_party_identifier_prefixes": ["nk_"]})
example(rejects = "identifier_words", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline void probe(nk_cross_tile_arguments_t const *arguments, tile_plan_t *plan) noexcept {
    plan->cell_count = arguments->cell_count;
}
"""), settings = {"identifier_words_refused": ["cell"], "third_party_identifier_prefixes": ["nk_"]})
example(rejects = "identifier_words", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline void probe(std::size_t bytes) noexcept {
    nk_cross_tile_arguments_t arguments {};
    arguments.depth_bytes = bytes;
}
inline void probe(tile_arguments_t &arguments) noexcept { arguments.cell_count = 0; }
"""), settings = {"identifier_words_refused": ["cell"], "third_party_identifier_prefixes": ["nk_"]})
example(rejects = "identifier_words", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline void probe(std::span<std::size_t const> values, tile_plan_t<int> plan) noexcept {
    plan.cell_count = values.size();
}
"""), settings = {"identifier_words_refused": ["cell"], "third_party_identifier_prefixes": ["nk_", "std::"]})
example(accepts = "identifier_words", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline void probe(nk_cross_tile_arguments_t *arguments, std::size_t count) noexcept {
    if (count && arguments) arguments->cell_count = 0;
}
"""), settings = {"identifier_words_refused": ["cell"], "third_party_identifier_prefixes": ["nk_"]})
example(accepts = "identifier_words", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline void probe(std::size_t bytes) noexcept {
    nk_cross_tile_arguments_t arguments {};
    char const closer = '}';
    arguments.cell_count = bytes;
}
"""), settings = {"identifier_words_refused": ["cell"], "third_party_identifier_prefixes": ["nk_"]})
example(accepts = "identifier_words", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline std::size_t probe(nk_cross_tile_arguments_t const *nk_arguments) noexcept {
    return nk_arguments->cell_count;
}
"""), settings = {"identifier_words_refused": ["cell"], "third_party_identifier_prefixes": ["nk_"]})
example(rejects = "identifier_words", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline void probe(nk_cross_tile_arguments_t &arguments, tile_plan_t *plan) noexcept {
    wrapper_of(plan)->arguments.cell_count = arguments.depth_slabs;
}
"""), settings = {"identifier_words_refused": ["cell"], "third_party_identifier_prefixes": ["nk_"]})
example(accepts = "identifier_words", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline void probe(nk_cross_tile_arguments_t &arguments, tile_plan_t plan = {}) noexcept {
    arguments.cell_count = plan.depth;
}
"""), settings = {"identifier_words_refused": ["cell"], "third_party_identifier_prefixes": ["nk_"]})
example(rejects = "identifier_words", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline void probe(tile_arguments_t &arguments) noexcept {
    { nk_cross_tile_arguments_t arguments {}; } arguments.cell_count = 0;
}
"""), settings = {"identifier_words_refused": ["cell"], "third_party_identifier_prefixes": ["nk_"]})
example(accepts = "identifier_words", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline void probe() noexcept {
    nk_cross_tile_arguments_t arguments {}; arguments.cell_count = 0; { tile_arguments_t arguments {}; }
}
"""), settings = {"identifier_words_refused": ["cell"], "third_party_identifier_prefixes": ["nk_"]})
example(accepts = "identifier_words", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline void probe(::nk_cross_tile_arguments_t &arguments) noexcept {
    arguments.cell_count = 0;
}
"""), settings = {"identifier_words_refused": ["cell"], "third_party_identifier_prefixes": ["nk_"]})
example(rejects = "identifier_words", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline void probe(tile_arguments_t &arguments) noexcept {
    { nk_cross_tile_arguments_t arguments {}; report("long_message_here"); } arguments.cell_count = 0;
}
"""), settings = {"identifier_words_refused": ["cell"], "third_party_identifier_prefixes": ["nk_"]})
example(accepts = "identifier_words", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline void probe(nk_cross_tile_arguments_t &arguments) noexcept {
    { tile_arguments_t arguments {}; report("long_message_here"); } arguments.cell_count = 0;
}
"""), settings = {"identifier_words_refused": ["cell"], "third_party_identifier_prefixes": ["nk_"]})
example(rejects = "identifier_words", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline std::size_t probe() noexcept { return probe::nk_cell_count; }
"""), settings = {"identifier_words_refused": ["cell"], "third_party_identifier_prefixes": ["nk_"]})
example(accepts = "identifier_words", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline void probe(nk_cross_tile_arguments_t * __restrict arguments) noexcept {
    arguments->cell_count = 0;
}
"""), settings = {"identifier_words_refused": ["cell"], "third_party_identifier_prefixes": ["nk_"]})

def _record_scopes(lines):
    """The scope each line starts in: "record" in a struct, class or union body, "code" in a function body, else another."""
    scopes = []
    kinds = [""]
    statement = ""
    for code in lines:
        scopes.append(kinds[-1])
        statement = statement + " " + code
        for found in re.finditer("[{};]", code):
            character = found.group(0)
            if character == "{":
                if kinds[-1] == "code":
                    kind = "code"
                elif (re.search("(^|[^A-Za-z0-9_])(struct|class|union)([^A-Za-z0-9_]|$)", statement) and
                      not re.search("(^|[^A-Za-z0-9_])enum([^A-Za-z0-9_]|$)", statement) and not ")" in statement):
                    kind = "record"
                elif re.search("(^|[^A-Za-z0-9_])namespace([^A-Za-z0-9_]|$)", statement):
                    kind = "namespace"
                else:
                    kind = "code"
                kinds.append(kind)
            elif character == "}" and len(kinds) > 1:
                kinds.pop()
            statement = ""
    return scopes

def _member_names(c):
    refused = c.setting("member_names_refused")
    if not refused:
        return []
    lines = c.lines(view = "code")
    scopes = _record_scopes(lines)
    misnamed = []
    for number in c.added():
        if number > len(lines):
            continue
        line = lines[number - 1]
        if (scopes[number - 1] != "record" or "(" in line or
            re.match(r"\s*(using|typedef|return|static_assert|friend|static|constexpr)\s", line) or
            not re.match(r"\s*[A-Za-z_][A-Za-z0-9_:<>, ]*[\s*&]+(const\s+)?" + IDENTIFIER + r"\s*(=[^;]*|\{[^}]*\})?;\s*$", line)):
            continue
        name = re.sub(r".*[\s*&]", "", re.sub(r"\s*(=[^;]*|\{[^}]*\})?;\s*$", "", line, 1), 1)
        stem = name.removesuffix("_")
        if stem in refused or re.search("_(bits|buffer|bitset)$", stem):
            misnamed.append("line %d: %s" % (number, line))
    if not misnamed:
        return []
    return [c.deny(misnamed, "%s names a member by its type or a role word alone; say what it holds and when, as the Lean\n" % c.path() +
                             "            State section of CONTRIBUTING.md asks:")]

check("member_names", _member_names, paths = within(["c", "cpp", "include", "src", "test", "bench"], [pattern[1:] for pattern in C_SOURCES]),
      view = "raw")
example(rejects = "member_names", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""struct attend_case_t {
    bytes_span_t buffer;
};
"""), settings = {"member_names_refused": ["buffer"]})
example(accepts = "member_names", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""struct attend_case_t {
    bytes_span_t query_bytes;
};
"""), settings = {"member_names_refused": ["buffer"]})

POINTER_MEMBER = (r"\s*((static|inline|constexpr)\s+)*(const\s+)?([A-Za-z_][A-Za-z0-9_:]*)(<[^;()]*>)?(\s+const)?\s*\*\s*(const\s+)?" +
                  r"([A-Za-z_][A-Za-z0-9_]*)\s*(=[^;]*|\{[^}]*\})?;\s*$")
MEMBER_NAME = r"\s*[A-Za-z_][A-Za-z0-9_:<>, ]*[\s*&]+(const\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(=[^;]*|\{[^}]*\})?;"
POINTER_COUNT_PAIR = (r"[(,]\s*(const\s+)?([A-Za-z_][A-Za-z0-9_:<>]*)(\s+const)?\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*(std::)?(size_t|nk_size_t)\s+" +
                      r"([A-Za-z_][A-Za-z0-9_]*)")

def _counts(pointer, count):
    """Whether `count` names the length of the range `pointer` names, as `values_count`, `values_length` or `count_of_values`."""
    stem = pointer.removesuffix("_")
    return count.removesuffix("_") in [stem + "_count", stem + "_size", stem + "_length", "count_of_" + stem]

def _pointer_count_members(c):
    pointers = []
    kind = {}
    pending = {}
    members = {}
    depth = 0
    c_linkage = 0
    statement = ""
    raw = c.lines()
    for number, line in enumerate(c.lines(view = "code"), 1):
        record = kind.get(depth, "") == "record"
        if record and not re.match(r"\s*(using|typedef|return|friend|static_assert)\s", line):
            member = re.match(MEMBER_NAME, line)
            if member:
                members[depth] = members.get(depth, []) + [member.group(2)]
        if (c.is_added(number) and not c_linkage and not re.search(r'extern\s+"C"', line) and
            not re.search("(vendor|device)-boundary", raw[number - 1])):
            pointer = re.match(POINTER_MEMBER, line) if record else None
            if pointer and not pointer.group(4) in ["void", "char"]:
                pending[depth] = pending.get(depth, []) + [[pointer.group(8), "line %d: %s" % (number, raw[number - 1])]]
            elif not re.search(r"(using\s+[A-Za-z_][A-Za-z0-9_]*\s*=|typedef)[^;]*\(\*", statement + " " + line):
                for pair in re.finditer(POINTER_COUNT_PAIR, line):
                    if not pair.group(2) in ["void", "char"] and _counts(pair.group(4), pair.group(7)):
                        pointers.append("line %d: %s" % (number, raw[number - 1]))
                        break
        statement = statement + " " + line
        for index in range(len(line)):
            character = line[index]
            if character == "{":
                depth += 1
                if kind.get(depth - 1, "") == "code":
                    kind[depth] = "code"
                elif re.search(r"(^|[^A-Za-z0-9_])(struct|class|union)\s+(alignas\([^)]*\)\s+)?[a-z][a-z0-9]*_[a-z0-9_]+_handle_t([^A-Za-z0-9_]|$)", statement):
                    kind[depth] = "handle"
                elif (re.search("(^|[^A-Za-z0-9_])(struct|class|union)([^A-Za-z0-9_]|$)", statement) and
                      not re.search("(^|[^A-Za-z0-9_])enum([^A-Za-z0-9_]|$)", statement)):
                    kind[depth] = "record"
                elif re.search("(^|[^A-Za-z0-9_])(namespace|extern)([^A-Za-z0-9_]|$)", statement):
                    kind[depth] = "namespace"
                    if not c_linkage and re.search(r'extern\s+"C"\s*\{', statement):
                        c_linkage = depth
                else:
                    kind[depth] = "code"
                statement = ""
            elif character == "}":
                if depth > 0:
                    if depth == c_linkage:
                        c_linkage = 0
                    names = members.get(depth, [])
                    pointers += [evidence for name, evidence in pending.get(depth, []) if any([_counts(name, count) for count in names])]
                    kind.pop(depth, None)
                    pending.pop(depth, None)
                    members.pop(depth, None)
                    depth -= 1
                statement = ""
            elif character == ";":
                statement = ""
    if not pointers:
        return []
    return [c.deny(pointers, "%s holds or takes a range as a raw pointer beside the count named after it - use a std::span,\n" % c.path() +
                             "            a NumKong view or a tape_view, or mark a register-bound or vendor line device-boundary or vendor-boundary:")]

check("pointer_count_members", _pointer_count_members, paths = ["*.hpp", "*.cpp", "*.cc"], exclude = ["vram_*", "*/vram_*", "*_kernels*"],
      view = "raw", patterns = {"pointer": r"\*"})
example(rejects = "pointer_count_members", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""struct attend_weights_t {
    float* weights;
    std::size_t weights_count;
};

inline float attend_sum(float const* values, std::size_t values_length) noexcept;
"""))
example(accepts = "pointer_count_members", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""struct dense_heads_view_t {
    dot_result_t* dots;
    std::size_t heads_count;
    server_t const* server;
    std::size_t size;
};

struct dense_heads_arguments_t {
    float* weights; // device-boundary
    std::size_t weights_count;
};

extern "C" {
void probe_rows_sum(float const *values, size_t values_count, float *result);
} // extern "C"
"""))
example(accepts = "pointer_count_members", path = "include/@project_include_prefix@/vram_probe.hpp", text = source_file("include/@project_include_prefix@/vram_probe.hpp", r"""struct attend_weights_t {
    float* weights;
    std::size_t weights_count;
};
"""))

def _nothrow_construction(c):
    if not any([c.path().startswith(directory + "/") for directory in c.setting("gated_source_directories")]):
        return []
    raw = c.lines()
    blanked = blank(c.lines(view = "code"), "literals")
    throwing = ["line %d: %s" % (number, raw[number - 1]) for number in added_hit_lines(c, ["make"])
                if not "vendor-boundary" in raw[number - 1] and
                re.search(r"(^|[^A-Za-z0-9_])std::make_(shared|unique)(_for_overwrite)?\s*<", blanked[number - 1])]
    if not throwing:
        return []
    return [c.deny(throwing, "%s calls std::make_shared/make_unique in library code; allocate nothrow and check, or mark\n" % c.path() +
                             "            the line vendor-boundary where a third-party API demands the owner:")]

check("nothrow_construction", _nothrow_construction, paths = C_SOURCES, view = "code", patterns = {"make": "make_(shared|unique)"})
example(rejects = "nothrow_construction", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""struct probe_state_t {
    int count;
};
inline void probe() noexcept { [[maybe_unused]] auto state = std::make_unique<probe_state_t>(); }
"""))
example(accepts = "nothrow_construction", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""struct probe_state_t {
    int count;
};
probe_state_t *cuda_make_unique() noexcept;
inline void probe() noexcept {
    // Never std::make_shared here: it throws
    [[maybe_unused]] auto first = cuda_make_unique();
    [[maybe_unused]] auto second = std::make_shared<probe_state_t>(); // vendor-boundary: the reader demands one
}
"""))

def _concept_names(c):
    code = c.lines(view = "code")
    stripped = [_without_strings("+" + code[line - 1]) for line in added_hit_lines(c, ["concept"])]
    misnamed = [line for line in stripped if re.search(r"(^\+|>)\s*concept\s+[A-Za-z_][A-Za-z0-9_]*\s*(=|$)", line) and
                not re.search(r"(^\+|>)\s*concept\s+an?_[A-Za-z0-9]", line)]
    if not misnamed:
        return []
    return [c.deny(misnamed, "%s declares a concept outside the a_/an_ noun-phrase form; name the requirement as\n" % c.path() +
                             "            a_resettable or an_allocator, so a constraint reads as a sentence:")]

check("concept_names", _concept_names, paths = ["*.hpp", "*.h", "*.cpp", "*.cc", "*.cu", "*.cuh", "*.hip", "*.metal"], view = "code",
      patterns = {"concept": "concept"})
example(rejects = "concept_names", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""template <typename value_type_>
concept resettable = requires(value_type_ &value) { value.reset(); };
"""))
example(accepts = "concept_names", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""template <typename value_type_>
concept a_resettable = requires(value_type_ &value) { value.reset(); };

template <typename allocator_type_>
concept an_allocator = requires(allocator_type_ &allocator) { allocator.allocate(1); };
"""))

def _empty_member_bytes(c):
    lines = c.lines(view = "code")
    scopes = _record_scopes(lines)
    padded = []
    for number in c.added():
        if number > len(lines):
            continue
        line = lines[number - 1]
        previous = lines[number - 2] if number > 1 else ""
        if (scopes[number - 1] != "record" or re.search("[()]", line) or "no_unique_address" in (line + previous).lower() or
            re.match(r"\s*(using|typedef|return|static_assert|friend|static|constexpr|inline)\s", line)):
            continue
        member = re.sub(r"\[\[[^\]]*\]\]", " ", line)
        for _ in range(len(member)):
            if not re.search("<[^<>]*>", member):
                break
            member = re.sub("<[^<>]*>", "", member)
        if "," in re.sub(r"(=|\{).*$", "", member, 1):
            continue
        if not re.match(r"\s*[A-Za-z_][A-Za-z0-9_: ]*\s+" + IDENTIFIER + r"\s*(=[^;]*|\{[^}]*\})?;\s*$", member):
            continue
        held = re.sub(r"\s+" + IDENTIFIER + r"\s*(=[^;]*|\{[^}]*\})?;\s*$", "", member, 1)
        held = re.sub(r"\s+const$", "", re.sub(r"^\s*((mutable|const|volatile)\s+)*", "", held, 1), 1)
        held = re.sub(".*::", "", held, 1)
        if ("allocator" in held and not re.fullmatch("(nk|sz)_allocator_t", held)) or held == "upstream_t":
            padded.append("line %d: %s" % (number, line))
    if not padded:
        return []
    return [c.deny(padded, "%s holds an allocator without [[no_unique_address]]; mark the member, so an empty allocator\n" % c.path() +
                           "            takes no bytes:")]

check("empty_member_bytes", _empty_member_bytes, paths = ["*.hpp", "*.cpp", "*.cc", "*.cu", "*.cuh", "*.hip"], view = "raw",
      patterns = {"allocator": "allocator|upstream_t"})
example(rejects = "empty_member_bytes", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""struct probe_allocator_t {};
struct probe_owner_t {
    int count;
    probe_allocator_t allocator;
};
"""))
example(accepts = "empty_member_bytes", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""struct probe_allocator_t {};
struct probe_owner_t {
    [[no_unique_address]] probe_allocator_t allocator;
    [[no_unique_address]]
    probe_allocator_t upstream;
    probe_allocator_t *shared_allocator;
    void reset(probe_allocator_t allocator) noexcept;
};
"""))
example(accepts = "empty_member_bytes", path = "include/@project_include_prefix@/probe.h", text = r"""/**
 *  @file include/@project_include_prefix@/probe.h
 *  @author Selftest
 *  @date January 1, 2026
 *  @brief One staged fixture for one rule.
 */
#pragma once

#include <stddef.h>

size_t probe(void);
""")
example(accepts = "empty_member_bytes", path = "include/@project_include_prefix@/probe.h", text = r"""/**
 *  @file include/@project_include_prefix@/probe.h
 *  @author Selftest
 *  @date January 1, 2026
 *  @brief One staged fixture for one rule.
 */
#ifndef PROBE_H_
# define PROBE_H_

#if defined(__cplusplus)
extern "C" {
#endif

int probe(void);

#if defined(__cplusplus)
}
#endif

# endif // PROBE_H_
""")
example(accepts = "empty_member_bytes", path = "include/@project_include_prefix@/probe.h", text = r"""/*  SPDX-License-Identifier: Apache-2.0 */

/**
 *  @file include/@project_include_prefix@/probe.h
 *  @author Selftest
 *  @date January 1, 2026
 *  @brief One staged fixture for one rule.
 */
#pragma once

int probe(void);
""")

GUARD_OPENER = r"\s*#\s*ifndef\s+(" + IDENTIFIER + r")\s*$"
CONDITIONAL_OPENER = r"\s*#\s*if(n?def)?([^A-Za-z0-9_]|$)"
CONDITIONAL_CLOSER = r"\s*#\s*endif([^A-Za-z0-9_]|$)"

def _include_guards_enclose_headers(c):
    shown = c.lines(view = "code")
    code = [[number, text] for number, text in enumerate(blank(shown, "literals"), 1) if text.strip()]
    opener = -1
    closer = -1
    for index, entry in enumerate(code):
        if re.match(r"\s*#\s*pragma\s+once\s*$", entry[1]):
            opener = index
            closer = len(code) - 1
            break
        macro = re.match(GUARD_OPENER, entry[1])
        if macro and index + 1 < len(code) and re.match(r"\s*#\s*define\s+" + macro.group(1) + r"\s*$", code[index + 1][1]):
            opener = index
            break
    if opener >= 0 and closer < 0:
        depth = 0
        for index in range(opener, len(code)):
            if re.match(CONDITIONAL_OPENER, code[index][1]):
                depth += 1
            elif re.match(CONDITIONAL_CLOSER, code[index][1]):
                depth -= 1
                if depth == 0:
                    closer = index
                    break
    if closer < 0:
        return [c.deny([], "%s lacks an include guard; open it with #pragma once, or with #ifndef and #define of one macro\n" % c.path() +
                           "            that its last line's #endif closes")]
    escaped = code[:opener] + code[closer + 1:]
    if not escaped:
        return []
    text = shown[escaped[0][0] - 1].strip()
    what = text if text.startswith("#") else re.match(IDENTIFIER + r"|\S", text).group(0)
    return [c.deny(["line %d: %s" % (entry[0], shown[entry[0] - 1].rstrip()) for entry in escaped],
                   "%s puts `%s` outside its include guard; move it inside, and break a cycle by moving the shared\n" % (c.path(), what) +
                   "            declaration into a lower header, not by hoisting the include:")]

check("include_guards_enclose_headers", _include_guards_enclose_headers, paths = ["*.h", "*.hpp", "*.cuh"], when = "always")
example(rejects = "include_guards_enclose_headers", path = "include/@project_include_prefix@/probe.h", text = r"""/**
 *  @file include/@project_include_prefix@/probe.h
 *  @author Selftest
 *  @date January 1, 2026
 *  @brief One staged fixture for one rule.
 */
#include <stddef.h>
#ifndef PROBE_H_
#define PROBE_H_

size_t probe(void);

#endif // PROBE_H_
""")
example(rejects = "include_guards_enclose_headers", path = "include/@project_include_prefix@/probe.h", text = r"""/**
 *  @file include/@project_include_prefix@/probe.h
 *  @author Selftest
 *  @date January 1, 2026
 *  @brief One staged fixture for one rule.
 */
#ifndef PROBE_H_
#define PROBE_H_

int probe(void);

#endif // PROBE_H_

int escaped(void);
""")
example(rejects = "include_guards_enclose_headers", path = "include/@project_include_prefix@/probe.h", text = r"""/**
 *  @file include/@project_include_prefix@/probe.h
 *  @author Selftest
 *  @date January 1, 2026
 *  @brief One staged fixture for one rule.
 */
#ifndef PROBE_H_
#define PROBE_HEADER_H_

int probe(void);

#endif // PROBE_H_
""")
example(rejects = "include_guards_enclose_headers", path = "include/@project_include_prefix@/probe.h", text = r"""/**
 *  @file include/@project_include_prefix@/probe.h
 *  @author Selftest
 *  @date January 1, 2026
 *  @brief One staged fixture for one rule.
 */
int probe(void);
""")
INCLUDE_ABOVE_GUARD = """/**
 *  @file include/@project_include_prefix@/probe.h
 *  @author Selftest
 *  @date January 1, 2026
 *  @brief One staged fixture for one rule.
 */
#include <stddef.h>
#pragma once

size_t probe(void);
int settled(void);
"""
example(rejects = "include_guards_enclose_headers", path = "include/@project_include_prefix@/probe.h", head = INCLUDE_ABOVE_GUARD,
        text = INCLUDE_ABOVE_GUARD.replace("int settled(void);\n", ""))

# The library's own headers and sources, where every type is spelled by the alias that owns it.
SPELLED_TYPE_SOURCES = within(["include"], [".h", ".hpp", ".cuh", ".hip", ".metal"]) + within(["src"], [".hpp", ".cpp", ".cuh", ".hip"])

check("decltype", paths = SPELLED_TYPE_SOURCES, patterns = {"decltype": r"(^|[^A-Za-z0-9_])decltype\s*\("},
      message = "{path} names a type through decltype; spell the owning alias,\n" + "            or add a member typedef where none exists:")
example(rejects = "decltype", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline void probe(int value) noexcept { decltype(value) copy = value; }
"""))
example(accepts = "decltype", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""/** Spells the alias rather than reaching for decltype. */
inline void probe(int value) noexcept { value_t copy = value; }
"""))
example(rejects = "decltype", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""struct probe_grid_t {
    template <typename... index_types_>
    constexpr decltype(auto) operator[](index_types_... idxs) const noexcept {
        return 0;
    }
};
"""))

DEDUCED_RETURN = (r"^\s*(\[\[[^\]]*\]\]\s*)*((static|inline|constexpr|consteval|virtual|friend|explicit)\s+)*" +
                  r"([A-Za-z_][A-Za-z0-9_:]*(<[^;{]*>)?\s+)?auto\b\s*[&*]*\s*(const\s+)?([A-Za-z_~][A-Za-z0-9_]*|operator[^\s(]*)\s*\(")
TEMPLATED_SELF = r"\(\s*this\s+(auto|[A-Za-z_][A-Za-z0-9_]*_)\s*(const\s*)?&&?\s*[A-Za-z_]"

def _deduced_returns(c):
    code = c.lines(view = "code")
    deduced = []
    for number in added_hit_lines(c, ["deduced"]):
        line = code[number - 1]
        if re.search(r"(=|return|\(|,)\s*\[[^\]]*\]\s*(<[^>]*>\s*)?\(", line):
            continue
        # A trailing return type spells what the call returns, as `auto probe(int key) -> int` does.
        if re.search(TEMPLATED_SELF, line) or (re.search(DEDUCED_RETURN, line) and not re.search(r"\)[^;{]*->", line)):
            deduced.append(number)
    if not deduced:
        return []
    return [c.deny(deduced, "%s deduces a return type or takes a templated self; spell the return type, and write\n" % c.path() +
                            "            const and non-const accessors as two overloads, `this ring_t &self` and `this ring_t const &self`:")]

check("deduced_returns", _deduced_returns, paths = SPELLED_TYPE_SOURCES, patterns = {"deduced": r"\bauto\b|\bthis\s"})
example(rejects = "deduced_returns", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""struct probe_ring_t {
    int newest_;

    template <typename self_type_>
    [[nodiscard]] auto &newest(this self_type_ &&self) noexcept {
        return self.newest_;
    }
};
"""))
example(rejects = "deduced_returns", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""struct probe_ring_t {
    using value_t = int;
    value_t oldest_;

    [[nodiscard]] std::convertible_to<value_t const &> auto &oldest_b(this auto &&self) noexcept {
        return self.oldest_;
    }
};
"""))
example(rejects = "deduced_returns", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""struct probe_table_t {
    static auto make(std::size_t count) noexcept {
        return probe_table_t {};
    }
};
"""))
example(rejects = "deduced_returns", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""struct probe_less_t {
    inline auto operator()(int x) const noexcept {
        return x < 0;
    }
};
"""))
example(accepts = "deduced_returns", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""template <typename value_type_>
struct basic_ring {
    using value_t = value_type_;
    value_t oldest_;

    [[nodiscard]] value_t &oldest(this basic_ring &self) noexcept {
        return self.oldest_;
    }
    [[nodiscard]] value_t const &oldest(this basic_ring const &self) noexcept {
        return self.oldest_;
    }
};

inline int probe(int const *items, int seq) noexcept {
    auto [table, status] = make(count);
    auto compare = [](int a, int b) noexcept { return a < b; };
    for (auto const &item : items) {
    }
    return [&]<std::size_t... index_>(std::index_sequence<index_...>) { return 1; }(seq);
    std::size_t count = make_count(items);
}
"""))

UNROLL_DIRECTIVE = r"^\s*#\s*pragma\s+unroll([^A-Za-z0-9_]|$)|_Pragma\s*\(\s*\"unroll([^A-Za-z0-9_]|$)"
UNROLL_TOKEN = r"[A-Za-z_][A-Za-z0-9_]*|[0-9][A-Za-z0-9_.']*|->|::|[^\s]"
UNROLL_JUMPS = ["break", "return", "goto"]
UNROLL_SKIPPED = ["for", "while", "do", "switch"]

def _unroll_constant(bound):
    """Whether a loop bound reads as a compile-time constant: literals, `_k` names, ALL_CAPS macros and `sizeof`."""
    folded = re.sub(r"(sizeof|alignof|__alignof__)\s*\([^()]*\)", "0", bound)
    folded = re.sub(r"[A-Za-z_][A-Za-z0-9_:]*_k([^A-Za-z0-9_]|$)", "0\\1", folded)
    folded = re.sub(r"(^|[^A-Za-z0-9_])[A-Z][A-Z0-9_]*([^A-Za-z0-9_]|$)", "\\g<1>0\\2", folded)
    folded = re.sub(r"(^|[^A-Za-z0-9_])[0-9][A-Za-z0-9]*", "\\g<1>0", folded)
    return re.fullmatch(r"[0\s+*/%()<>&|^~-]*", folded) != None

def _unrolled_loops(c):
    """Each unroll directive of the file, read in the code view, with the `for` header that follows it.

    A record holds the directive's `line`, its `count` without brackets, the header's `first` and `last` lines and
    the `column` after its closing bracket, the loop `counter`, the `condition`,
    the `limit` it compares the counter with through `!=` or `<`, else None, and that limit again as the `bound` when
    the loop counts from 0 by one, else None.
    """
    code = c.lines(view = "code")
    loops = []
    for number in c.hit_lines("unroll"):
        line = code[number - 1]
        directive = re.search(r"#\s*pragma\s+unroll(.*)$", line)
        tail = ""
        if directive:
            count = directive.group(1)
        else:
            directive = re.search(r"_Pragma\s*\(\s*\"unroll([^\"]*)\"\s*\)(.*)$", line)
            if not directive:
                continue
            count = directive.group(1)
            tail = directive.group(2)
        count = re.sub(r"\s+", " ", re.sub(r"\\\s*$", "", count)).strip()
        if count.startswith("(") and count.endswith(")"):
            count = count[1:-1].strip()
        loop = {"line": number, "count": count, "first": 0, "last": 0, "column": 0,
                "counter": "", "condition": "", "limit": None, "bound": None}
        loops.append(loop)
        # The header starts with `for (` on the directive's own line, after `_Pragma`, or on the next code line.
        start = number
        offset = len(line) - len(tail)
        if not re.match(r"\s*for\s*\(", tail):
            start = 0
            for following in range(number + 1, min(number + 4, len(code)) + 1):
                text = code[following - 1]
                if re.match(r"\s*\\?\s*$", text):
                    continue
                if re.match(r"\s*for\s*\(", text):
                    start = following
                    offset = 0
                break
        if not start:
            continue
        depth = 0
        header = ""
        opened = False
        for scanned in range(start, min(start + 8, len(code)) + 1):
            text = code[scanned - 1]
            begin = offset if scanned == start else 0
            for position in range(begin, len(text)):
                character = text[position]
                if character == "(":
                    depth += 1
                    if depth == 1 and not opened:
                        opened = True
                        continue
                elif character == ")":
                    depth -= 1
                    if depth == 0 and opened:
                        loop["first"], loop["last"], loop["column"] = start, scanned, position + 1
                        break
                if opened:
                    header += character
            if loop["last"]:
                break
            header = re.sub(r"\\\s*$", "", header) + " "
        parts = header.split(";")
        if not loop["last"] or len(parts) != 3:
            continue
        initial, condition, step = parts[0].strip(), parts[1].strip(), parts[2].strip()
        named = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*(=|\{)", initial) or re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)", condition)
        if not named:
            continue
        counter = named.group(1)
        loop["counter"], loop["condition"] = counter, re.sub(r"\s+", " ", condition)
        compared = re.fullmatch(counter + r"\s*(!=|<)\s*(.+)", condition)
        if compared and not re.search(r"&&|\|\||\?|,", compared.group(2)):
            loop["limit"] = re.sub(r"\s+", " ", compared.group(2)).strip()
        if (loop["limit"] != None and
            re.search(r"(=|\{)\s*0[uUlL]*\s*\}?$", initial) and
            re.fullmatch(r"\+\+\s*" + counter + "|" + counter + r"\s*\+\+|" + counter + r"\s*\+=\s*1[uU]?", step)):
            loop["bound"] = loop["limit"]
    return loops

def _unroll_judgement(loop):
    """Which count rule a directive breaks: "bare", "mismatch", "depth" or "one" for `unroll 1`, else ""."""
    count = loop["count"]
    if count == "":
        return "bare"
    if re.fullmatch(r"1[uU]?", count):
        return "one"
    if count == loop["bound"]:
        return ""
    if re.fullmatch(r"[0-9]+[uUlL]*", count):
        return "depth"
    if loop["limit"] != None and not _unroll_constant(loop["limit"]):
        return ""
    return "mismatch"

def _unroll_touched(c, loop):
    """Whether the change adds the directive's line or any line of the loop header it governs."""
    return any([c.is_added(number) for number in range(loop["line"], max(loop["line"], loop["last"]) + 1)])

def _unroll_count_names_bound(c):
    if not c.hit_lines("unroll"):
        return []
    lines = [loop["line"] for loop in _unrolled_loops(c)
             if _unroll_touched(c, loop) and (_unroll_judgement(loop) == "bare" or _unroll_judgement(loop) == "mismatch")]
    if not lines:
        return []
    return [c.deny(lines, "%s leaves an unroll count bare or apart from the loop's bound, so the trip count is not visibly fixed;\n" % c.path() +
                          "            write `#pragma unroll K` over `for (i = 0; i != K; ++i)`, the same token K in both:")]

check("unroll_count_names_bound", _unroll_count_names_bound, paths = C_SOURCES, view = "code",
      patterns = {"unroll": UNROLL_DIRECTIVE, "loop": r"(^|[^A-Za-z0-9_])for\s*\("})
example(rejects = "unroll_count_names_bound", path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Sums the lanes. */
__device__ int probe(int const *values) noexcept {
    int total = 0;
#pragma unroll
    for (int lane = 0; lane != probe_lanes_k; ++lane) total += values[lane];
    return total;
}
"""))
example(rejects = "unroll_count_names_bound", path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Sums the lanes. */
__device__ int probe(int const *values) noexcept {
    int total = 0;
#pragma unroll probe_rows_k
    for (int lane = 0; lane < probe_lanes_k; ++lane) total += values[lane];
    return total;
}
"""))
example(rejects = "unroll_count_names_bound", path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Reduces a warp by halving the shuffle offset. */
__device__ float probe(float partial) noexcept {
#pragma unroll probe_lanes_log2_k
    for (unsigned offset = probe_lanes_k / 2; offset; offset >>= 1) partial += __shfl_down_sync(~0u, partial, offset);
    return partial;
}
"""))
example(accepts = "unroll_count_names_bound", path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Sums the lanes, then the rows in flight. */
__device__ int probe(int const *values, int band_first, int band_end) noexcept {
    int total = 0;
#pragma unroll probe_lanes_k
    for (int lane = 0; lane != probe_lanes_k; ++lane) total += values[lane];
#pragma unroll probe_rows_in_flight_k
    for (int row = band_first; row < band_end; ++row) total += values[row];
    return total;
}
"""))
example(rejects = "unroll_count_names_bound", path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Scans a warp's prefix. */
__device__ unsigned long long probe(unsigned long long inclusive, unsigned lane) noexcept {
#pragma unroll
    for (unsigned offset = 1; offset < 32; offset <<= 1) {
        unsigned long long const other = __shfl_up_sync(~0u, inclusive, offset);
        if (lane >= offset) inclusive += other;
    }
    return inclusive;
}
"""))
example(accepts = "unroll_count_names_bound", path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Scans a warp's prefix. */
__device__ unsigned long long probe(unsigned long long inclusive, unsigned lane) noexcept {
#pragma unroll nk_warp_lanes_log2_cuda_k
    for (unsigned step = 0; step != nk_warp_lanes_log2_cuda_k; ++step) {
        unsigned const offset = 1u << step;
        unsigned long long const other = __shfl_up_sync(~0u, inclusive, offset);
        if (lane >= offset) inclusive += other;
    }
    return inclusive;
}
"""))
example(rejects = "unroll_count_names_bound", path = "include/@project_include_prefix@/probe.cuh", text = source_file("include/@project_include_prefix@/probe.cuh", r"""#define nk_probe_panel_(scores, smallest)                                                                       \
    do {                                                                                                         \
        _Pragma("unroll") for (unsigned chunk = 32; chunk < nk_attention_panel_blackwell_k; chunk += 32) {       \
            smallest = nk_probe_load_(scores + chunk, smallest);                                                 \
        }                                                                                                        \
    } while (0)
"""))
example(accepts = "unroll_count_names_bound", path = "include/@project_include_prefix@/probe.cuh", text = source_file("include/@project_include_prefix@/probe.cuh", r"""#define nk_probe_panel_(scores, smallest)                                                                       \
    do {                                                                                                         \
        _Pragma("unroll nk_attention_later_chunks_blackwell_k")                                                  \
        for (unsigned chunk = 0; chunk != nk_attention_later_chunks_blackwell_k; ++chunk) {                      \
            smallest = nk_probe_load_(scores + (chunk + 1) * 32, smallest);                                      \
        }                                                                                                        \
    } while (0)
"""))
example(rejects = "unroll_count_names_bound", path = "include/@project_include_prefix@/probe.cuh", text = source_file("include/@project_include_prefix@/probe.cuh", r"""#define nk_probe_pieces_(values, total)                                                                         \
    do {                                                                                                         \
        _Pragma("unroll") for (unsigned offset = 0; offset != piece_values; ++offset) {                         \
            total += values[offset];                                                                             \
        }                                                                                                        \
    } while (0)
"""))
example(accepts = "unroll_count_names_bound", path = "include/@project_include_prefix@/probe.cuh", text = source_file("include/@project_include_prefix@/probe.cuh", r"""#define nk_probe_pieces_(values, total)                                                                         \
    do {                                                                                                         \
        _Pragma("unroll piece_values") for (unsigned offset = 0; offset != piece_values; ++offset) {            \
            total += values[offset];                                                                             \
        }                                                                                                        \
    } while (0)
"""))

def _unroll_reads_counter(condition, names):
    """Whether a condition's tokens name the counter, or a local derived from it, outside array subscripts."""
    depth = 0
    for token in condition:
        if token == "[":
            depth += 1
        elif token == "]":
            depth -= 1
        elif depth == 0 and token in names:
            return True
    return False

def _unroll_bound_exits(code, loop, limit):
    """The lines of `break`, `return` and `goto` in the loop's own scope whose nearest `if` condition reads its counter,
    or a local the loop's own scope declares from it, as `size_t const index = first + step * lanes`.

    One pass over the tokens after the header keeps a stack of brace frames, `[kind, condition, statement, parens,
    last_if]`: a lambda, a brace initializer, a nested loop or a switch opens a skipped frame, an `if` or `else` body
    carries its condition, and the frame's `last_if` is the condition an `else` that follows a closed `if` inverts.
    """
    names = [loop["counter"]]
    exits = []
    frames = [["body", [], [], 0, []]]
    statement = []
    parens = 0
    condition = []
    condition_start = -1
    condition_parens = -1
    condition_end = -1
    pending_if = False
    skipped = 0
    braced = None
    ending = False
    for number in range(loop["last"], min(loop["last"] + limit, len(code)) + 1):
        text = code[number - 1]
        if number != loop["last"] and re.match(r"\s*#", text):
            continue
        tokens = re.findall(UNROLL_TOKEN, text[loop["column"]:] if number == loop["last"] else text)
        for token in tokens:
            if ending:
                if token == "else":
                    ending = False
                else:
                    return exits
            if braced == None:
                braced = token == "{"
                if braced:
                    continue
            if token == "\\":
                continue
            if token == "(":
                if pending_if:
                    pending_if = False
                    condition_start = len(statement) + 1
                    condition_parens = parens
                parens += 1
            elif token == ")":
                parens -= 1
                if parens == condition_parens:
                    condition = statement[condition_start:]
                    condition_parens = -1
                    condition_end = len(statement) + 1
            elif token == "if" and parens == 0:
                pending_if = True
            elif token == "{":
                kind = "skip"
                if parens == 0 and not any([word in statement for word in UNROLL_SKIPPED]):
                    if not statement:
                        kind = "block"
                    elif statement[0] in ["if", "else"] and len(statement) == condition_end:
                        kind = "if"
                    elif statement[-1] == "else":
                        kind = "else"
                carried = condition if kind == "if" else frames[-1][4] if kind == "else" else []
                frames.append([kind, carried, statement, parens, []])
                skipped += 1 if kind == "skip" else 0
                statement, parens, condition, condition_end = [], 0, [], -1
                continue
            elif token == "}":
                frame = frames.pop()
                if not frames:
                    return exits
                skipped -= 1 if frame[0] == "skip" else 0
                if frame[0] == "skip" and (frame[3] > 0 or (frame[2] and not any([word in frame[2] for word in UNROLL_SKIPPED]))):
                    statement, parens = frame[2], frame[3]
                    continue
                frames[-1][4] = frame[1] if frame[0] == "if" else []
                statement, parens, condition, condition_end = [], 0, [], -1
                if len(frames) == 1 and not braced:
                    ending = True
                continue
            elif token == ";" and parens == 0:
                assigned = statement.index("=") if "=" in statement else 0
                if (assigned > 1 and skipped == 0 and not statement[0] in ["if", "else", "return"] and
                    re.match(r"[A-Za-z_]", statement[assigned - 1]) and statement[assigned + 1:assigned + 2] != ["="] and
                    _unroll_reads_counter(statement[assigned + 1:], names)):
                    names.append(statement[assigned - 1])
                frames[-1][4] = condition if statement and statement[0] in ["if", "else"] else []
                statement, condition, condition_end = [], [], -1
                if len(frames) == 1 and not braced:
                    return exits
                continue
            elif token in UNROLL_JUMPS and parens == 0 and skipped == 0 and not any([word in statement for word in UNROLL_SKIPPED]):
                nearest = condition
                if not nearest and statement and statement[0] == "else":
                    nearest = frames[-1][4]
                if not nearest and not statement:
                    nearest = frames[-1][1]
                if _unroll_reads_counter(nearest, names):
                    exits.append(number)
            statement.append(token)
    return exits

def _unrolled_loop_exits_on_bound(c):
    if not c.hit_lines("unroll"):
        return []
    code = blank(c.lines(view = "code"), "literals")
    raw = c.lines(view = "raw")
    lines = []
    for loop in _unrolled_loops(c):
        if not loop["last"] or not loop["counter"] or _unroll_judgement(loop) == "one":
            continue
        touched = _unroll_touched(c, loop)
        for number in _unroll_bound_exits(code, loop, len(code)):
            reasoned = "//" in raw[number - 1] or (number > 1 and re.match(COMMENT_LINE, raw[number - 2]) != None)
            if (touched or c.is_added(number)) and not reasoned and not number in lines:
                lines.append(number)
    if not lines:
        return []
    return [c.deny(sorted(lines), "%s leaves an unrolled loop on a check of its counter, which rolls it back with a stack frame;\n" % c.path() +
                                  "            skip the step with `continue`, keep `break` or `return` for exits on data,\n" +
                                  "            or say on the line above why leaving early is cheaper here:")]

check("unrolled_loop_exits_on_bound", _unrolled_loop_exits_on_bound, paths = C_SOURCES, view = "code",
      patterns = {"unroll": UNROLL_DIRECTIVE, "loop": r"(^|[^A-Za-z0-9_])for\s*\(",
                  "exit": r"(^|[^A-Za-z0-9_])(break|return|goto)([^A-Za-z0-9_]|$)"})
example(accepts = "unrolled_loop_exits_on_bound", path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Shifts the entries above a rank. */
__device__ void probe(unsigned rank, unsigned *entries) noexcept {
#pragma unroll 4
    for (unsigned step = 0; step != 4; ++step) {
        unsigned const level = 3 - step;
        // Lower levels keep their ranks, and leaving skips their shuffles.
        if ((level + 1) * 32 <= rank) break;
        entries[level] = entries[level] + 1;
    }
}
"""))
example(rejects = "unrolled_loop_exits_on_bound", path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Folds a batch of keys. */
__device__ void probe(nk_size_t first, nk_reduce_arguments_t const *arguments, nk_u64_t const *raws) noexcept {
    nk_i64_t key;
#pragma unroll nk_reduce_batch_simt_k
        for (unsigned step = 0; step != nk_reduce_batch_simt_k; ++step) {
            nk_size_t const index = first + step * nk_reduce_lanes_simt_();
            if (index >= arguments->count) break;
            if (!nk_reduce_order_simt_(raws[step], &key)) continue;
        }
}
"""))
example(accepts = "unrolled_loop_exits_on_bound", path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Folds a batch of keys. */
__device__ void probe(nk_size_t first, nk_reduce_arguments_t const *arguments, nk_u64_t const *raws) noexcept {
    nk_i64_t key;
#pragma unroll nk_reduce_batch_simt_k
        for (unsigned step = 0; step != nk_reduce_batch_simt_k; ++step) {
            nk_size_t const index = first + step * nk_reduce_lanes_simt_();
            if (index >= arguments->count) continue;
            if (!nk_reduce_order_simt_(raws[step], &key)) continue;
        }
}
"""))
example(rejects = "unrolled_loop_exits_on_bound", also = ["unroll_count_names_bound"], path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Runs the automaton over a window. */
__device__ sz_size_t probe(sz_u8_t const *table, sz_u8_t const *columns, sz_size_t count, sz_u8_t *state) noexcept {
    sz_size_t index;
#pragma unroll
    for (index = 0; index != sz_regex_run_bytes_simt_k; ++index) {
        if (index == count) break;
        *state = sz_regex_move_simt_(table, *state, columns[index]);
        if (*state == 0) return index + 1;
    }
    return index;
}
"""))
example(accepts = "unrolled_loop_exits_on_bound", path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Runs the automaton over a window. */
__device__ sz_size_t probe(sz_u8_t const *table, sz_u8_t const *columns, sz_size_t count, sz_u8_t *state) noexcept {
    sz_size_t index;
#pragma unroll sz_regex_run_bytes_simt_k
    for (index = 0; index != sz_regex_run_bytes_simt_k; ++index) {
        if (index >= count) continue;
        *state = sz_regex_move_simt_(table, *state, columns[index]);
        if (*state == 0) return index + 1;
        if (columns[index] == '"') return index;
    }
    return index;
}
"""))
example(accepts = "unrolled_loop_exits_on_bound", path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Finds the first lane whose entry is unexpanded, skipping the rows past the count. */
__device__ int probe(probe_entry_t const *entries, unsigned count) noexcept {
    int found = -1;
#pragma unroll probe_steps_k
    for (unsigned step = 0; step != probe_steps_k; ++step) {
        auto const lane_of = [&](unsigned lane) {
            if (lane >= step) return lane;
            return step;
        };
        for (unsigned row = 0; row != count; ++row)
            if (row + step >= count) break;
        switch (step) {
        case 0: break;
        default: found = lane_of(step);
        }
        if (entries[step].expanded == 0) return step;
    }
    return found;
}
"""))
example(accepts = "unrolled_loop_exits_on_bound", path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Steps the automaton over the four bytes of a quad, leaving on an accepting state. */
__device__ sz_bool_t probe(sz_u32_t quad, sz_u32_t state) noexcept {
    unsigned lane;
#pragma unroll 4
    for (lane = 0; lane != 4; ++lane) {
        state = sz_probe_step_(state, (sz_u8_t)(quad >> (lane * 8)));
        if (sz_probe_accepts_(state)) return sz_true_k;
    }
    return sz_false_k;
}
"""))
example(rejects = "unrolled_loop_exits_on_bound", path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Copies a batch, leaving at the end of the input. */
__device__ void probe(float *batch, float const *values, unsigned first, unsigned count) noexcept {
#pragma unroll probe_batch_k
    for (unsigned step = 0; step != probe_batch_k; ++step) {
        if (first + step < count) {
            batch[step] = values[first + step];
        }
        else {
            return;
        }
    }
}
"""))

def _unroll_bound_is_constant(c):
    if not c.hit_lines("unroll"):
        return []
    lines = []
    for loop in _unrolled_loops(c):
        if not loop["last"] or not _unroll_touched(c, loop) or (loop["count"] != "" and loop["count"] != loop["bound"]):
            continue
        condition = re.sub(r"(sizeof|alignof|__alignof__)\s*\(", "(", loop["condition"])
        if re.search(r"->|[A-Za-z0-9_\])]\s*\.\s*[A-Za-z_]|[A-Za-z_][A-Za-z0-9_]*\s*\(", condition):
            lines.append(loop["first"])
    if not lines:
        return []
    return [c.deny(lines, "%s fully unrolls a loop bounded by a field, a pointer or a call, which unrolls only while it folds;\n" % c.path() +
                          "            run to a named capacity and guard each step: `for (i = 0; i != capacity_k; ++i) if (i < count) ...`:")]

check("unroll_bound_is_constant", _unroll_bound_is_constant, paths = C_SOURCES, view = "code",
      patterns = {"unroll": UNROLL_DIRECTIVE, "loop": r"(^|[^A-Za-z0-9_])for\s*\("})
example(rejects = "unroll_bound_is_constant", also = ["unroll_count_names_bound"], path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Clears the output tiles. */
__device__ void probe(nk_attention_frame_ampere_t frame) noexcept {
    nk_fui32_t output[nk_attention_wide_depth_ampere_k / 8][4];
#pragma unroll
    for (unsigned tile = 0; tile < frame.max_tiles; ++tile)
#pragma unroll
        for (unsigned element = 0; element < 4; ++element) output[tile][element].u = 0;
}
"""))
example(accepts = "unroll_bound_is_constant", path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Clears the output tiles. */
__device__ void probe(unsigned max_tiles) noexcept {
    nk_fui32_t output[nk_attention_tiles_ampere_k][4];
#pragma unroll nk_attention_tiles_ampere_k
    for (unsigned tile = 0; tile != nk_attention_tiles_ampere_k; ++tile)
        if (tile < max_tiles)
#pragma unroll 4
            for (unsigned element = 0; element != 4; ++element) output[tile][element].u = 0;
    unsigned long long bytes = 0;
#pragma unroll sizeof(nk_fui32_t)
    for (unsigned byte = 0; byte != sizeof(nk_fui32_t); ++byte) bytes += byte;
}
"""))
example(rejects = "unroll_bound_is_constant", also = ["unroll_count_names_bound"], path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Sums the steps of a schedule. */
__device__ unsigned probe(probe_schedule_t const *schedule) noexcept {
    unsigned total = 0;
#pragma unroll
    for (unsigned step = 0; step < probe_steps(schedule); ++step) total += step;
    return total;
}
"""))
example(accepts = "unroll_bound_is_constant", path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Folds the equality masks of a lane's words. */
__device__ sz_u64_t probe(sz_u64_t const *masks, sz_size_t words_per_lane) noexcept {
    sz_u64_t folded = 0;
#pragma unroll sz_levenshtein_thread_words_max_simt_k
    for (sz_size_t word = 0; word != sz_levenshtein_thread_words_max_simt_k; ++word) {
        if (word >= words_per_lane) continue;
        sz_u64_t const equality = masks[word];
        folded |= equality;
    }
    return folded;
}
"""))

def _unroll_depth_is_named(c):
    if not c.hit_lines("unroll"):
        return []
    lines = [loop["line"] for loop in _unrolled_loops(c) if _unroll_touched(c, loop) and _unroll_judgement(loop) == "depth"]
    if not lines:
        return []
    return [c.deny(lines, "%s unrolls by a literal depth that is not the loop's bound;\n" % c.path() +
                          "            name the depth as a constant whose doc comment says what hardware it trades and where it was measured:")]

check("unroll_depth_is_named", _unroll_depth_is_named, paths = C_SOURCES, view = "code",
      patterns = {"unroll": UNROLL_DIRECTIVE, "loop": r"(^|[^A-Za-z0-9_])for\s*\("})
example(rejects = "unroll_depth_is_named", path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Sums a column band in order. */
__device__ float probe(std::size_t band_first, std::size_t band_end, float const *values) noexcept {
    float total = 0;
#pragma unroll 16 // keeps the band's loads in flight ahead of the ordered sum
    for (std::size_t row = band_first; row < band_end; ++row) total += values[row];
    return total;
}
"""))
example(accepts = "unroll_depth_is_named", path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Sums a column band in order. */
__device__ float probe(std::size_t band_first, std::size_t band_end, float const *values) noexcept {
    float total = 0;
#pragma unroll util::band_loads_in_flight_k
    for (std::size_t row = band_first; row < band_end; ++row) total += values[row];
    return total;
}
"""))
example(rejects = "unroll_depth_is_named", path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Scores the fragments of a row. */
__device__ float probe(probe_storage_t const &storage, float const *query) noexcept {
    float score = 0;
#pragma unroll 4
    for (unsigned fragment = 0; fragment != storage.geometry.row_fragments; ++fragment) score += query[fragment];
    return score;
}
"""))
example(accepts = "unroll_depth_is_named", path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Scores the fragments of a row. */
template <typename schedule_>
__device__ float probe(probe_storage_t const &storage, float const *query) noexcept {
    float score = 0;
#pragma unroll schedule_::pairwise_fragments_in_flight_k
    for (unsigned fragment = 0; fragment != storage.geometry.row_fragments; ++fragment) score += query[fragment];
    return score;
}
"""))

def _unroll_one_has_reason(c):
    raw = c.lines()
    lines = []
    for hit in c.hits("one"):
        line = raw[hit.line - 1]
        above = raw[hit.line - 2] if hit.line >= 2 else ""
        if "_Pragma" in hit.text or re.search(r"\\\s*$", line):
            reasoned = re.search(r"/\*.*\*/", line[hit.end:]) or re.match(r"\s*/\*.*\*/\s*\\?\s*$", above)
        else:
            reasoned = "//" in line[hit.end:] or re.match(r"\s*//", above)
        if not reasoned:
            lines.append(hit.line)
    if not lines:
        return []
    return [c.deny(lines, "%s keeps a loop rolled with `unroll 1` and gives no reason; say why on its line or the line above,\n" % c.path() +
                          "            in a `//` comment, or a `/* */` one inside a macro:")]

check("unroll_one_has_reason", _unroll_one_has_reason, paths = C_SOURCES, view = "code",
      patterns = {"one": r"(#\s*pragma\s+unroll|_Pragma\s*\(\s*\"unroll)\s+1[uU]?([^A-Za-z0-9_.]|$)"})
example(rejects = "unroll_one_has_reason", path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Visits the candidates in order. */
__device__ unsigned probe(unsigned candidates_count) noexcept {
    unsigned visited = 0;
#pragma unroll 1
    for (unsigned candidate = 0; candidate < candidates_count; ++candidate) visited += candidate;
    return visited;
}
"""))
example(accepts = "unroll_one_has_reason", path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Visits the candidates in order. */
__device__ unsigned probe(unsigned candidates_count) noexcept {
    unsigned visited = 0;
    // Each visit waits on the previous one's write, so copies only grow the kernel.
#pragma unroll 1
    for (unsigned candidate = 0; candidate < candidates_count; ++candidate) visited += candidate;
#pragma unroll 1 // A runtime trip, and the body is already latency-bound.
    for (unsigned candidate = 0; candidate < candidates_count; ++candidate) visited -= candidate;
    return visited;
}
"""))
example(rejects = "unroll_one_has_reason", path = "include/@project_include_prefix@/probe.cuh", text = source_file("include/@project_include_prefix@/probe.cuh", r"""#define nk_probe_chunks_(first, chunks, threads, total)                                                         \
    do {                                                                                                         \
        _Pragma("unroll 1") for (nk_size_t chunk = first; chunk < chunks; chunk += threads) {                    \
            total += chunk;                                                                                      \
        }                                                                                                        \
    } while (0)
"""))
example(accepts = "unroll_one_has_reason", path = "include/@project_include_prefix@/probe.cuh", text = source_file("include/@project_include_prefix@/probe.cuh", r"""#define nk_probe_chunks_(first, chunks, threads, total)                                                         \
    do {                                                                                                         \
        /* A grid-stride walk: its trip count is the grid's, so copies only grow the kernel. */                  \
        _Pragma("unroll 1") for (nk_size_t chunk = first; chunk < chunks; chunk += threads) {                    \
            total += chunk;                                                                                      \
        }                                                                                                        \
    } while (0)
"""))

UNROLL_COMPILER_GATE = r"^\s*#\s*(el)?if.*(__clang__|__GNUC__|__NVCC__|__CUDACC__|__CUDA_ARCH__|__HIP__|__HIPCC__|_MSC_VER|__INTEL_COMPILER|__INTEL_LLVM_COMPILER)"

def _unroll_spelling(c):
    lines = [hit.line for hit in c.hits("spelling")]
    code = c.lines(view = "code")
    for hit in c.hits("directive"):
        if hit.line >= 2 and re.search(UNROLL_COMPILER_GATE, code[hit.line - 2]) and not hit.line in lines:
            lines.append(hit.line)
        elif hit.line >= 2 and re.match(r"\s*#\s*(el|else)", code[hit.line - 2]) and not hit.line in lines:
            for above in range(hit.line - 2, max(0, hit.line - 6), -1):
                if re.search(UNROLL_COMPILER_GATE, code[above - 1]):
                    lines.append(hit.line)
                    break
    if not lines:
        return []
    return [c.deny(sorted(lines), "%s spells an unroll for one compiler, in brackets or with a literal GCC count; write `#pragma unroll K`\n" % c.path() +
                                  "            on GPUs, `_Pragma(\"unroll K\")` in macros and `#pragma GCC unroll K` on CPUs, with a named K and no #if:")]

check("unroll_spelling", _unroll_spelling, paths = C_SOURCES, view = "code",
      patterns = {"spelling": r"#\s*pragma\s+clang\s+loop\s+unroll|(#\s*pragma\s+|_Pragma\s*\(\s*\")GCC\s+unroll\s+\(?[0-9]|" +
                              r"(#\s*pragma\s+|_Pragma\s*\(\s*\")unroll\s*\(",
                  "directive": r"#\s*pragma\s+(GCC\s+)?unroll([^A-Za-z0-9_]|$)|#\s*pragma\s+clang\s+loop\s+unroll|_Pragma\s*\(\s*\"(GCC\s+)?unroll"})
example(rejects = "unroll_spelling", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Counts the classes a line break may follow. */
static sz_size_t probe(sz_u8_t const *classes) {
    sz_size_t total = 0;
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 64
#endif
    for (sz_size_t cls = 0; cls < sz_line_break_class_count_k; ++cls) total += classes[cls];
    return total;
}
"""))
example(accepts = "unroll_spelling", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** Counts the classes a line break may follow. */
static sz_size_t probe(sz_u8_t const *classes) {
    sz_size_t total = 0;
#pragma GCC unroll sz_line_break_class_count_k
    for (sz_size_t cls = 0; cls != sz_line_break_class_count_k; ++cls) total += classes[cls];
    return total;
}
"""))
example(rejects = "unroll_spelling", path = "src/probe.cu", text = source_file("src/probe.cu", r"""/** Sums the lanes. */
__device__ int probe(int const *values) noexcept {
    int total = 0;
#pragma unroll (probe_lanes_k)
    for (int lane = 0; lane != probe_lanes_k; ++lane) total += values[lane];
    return total;
}
"""))

# endregion C and C++ Idioms

# region Formatters

def _text_lines(text):
    """Splits text into lines as `diff` reads them: a final line without a newline keeps a `\\n` mark of its own."""
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    elif lines:
        lines[-1] += "\n"
    return lines

def _line_diff_hunks(old, new):
    """The `[old_start, old_count, new_start, new_count, removed, inserted]` hunks `diff -U0` prints between two line lists."""
    prefix = 0
    for index in range(min(len(old), len(new))):
        if old[index] != new[index]:
            break
        prefix = index + 1
    suffix = 0
    for index in range(min(len(old), len(new)) - prefix):
        if old[len(old) - 1 - index] != new[len(new) - 1 - index]:
            break
        suffix = index + 1
    a = old[prefix:len(old) - suffix]
    b = new[prefix:len(new) - suffix]
    n = len(a)
    m = len(b)
    frontier = {1: 0}
    trace = []
    for distance in range(n + m + 1):
        trace.append(dict(frontier))
        reached = False
        for diagonal in range(-distance, distance + 1, 2):
            if diagonal == -distance or (diagonal != distance and frontier.get(diagonal - 1, 0) < frontier.get(diagonal + 1, 0)):
                x = frontier.get(diagonal + 1, 0)
            else:
                x = frontier.get(diagonal - 1, 0) + 1
            y = x - diagonal
            for _ in range(min(n - x, m - y)):
                if a[x] != b[y]:
                    break
                x += 1
                y += 1
            frontier[diagonal] = x
            if x >= n and y >= m:
                reached = True
                break
        if reached:
            break
    moves = []
    x = n
    y = m
    for distance in reversed(range(len(trace))):
        frontier = trace[distance]
        diagonal = x - y
        if diagonal == -distance or (diagonal != distance and frontier.get(diagonal - 1, 0) < frontier.get(diagonal + 1, 0)):
            previous = diagonal + 1
        else:
            previous = diagonal - 1
        previous_x = frontier.get(previous, 0)
        previous_y = previous_x - previous
        for _ in range(min(x - previous_x, y - previous_y)):
            moves.append("=")
            x -= 1
            y -= 1
        if distance > 0:
            moves.append("+" if x == previous_x else "-")
        x = previous_x
        y = previous_y
    moves = ["="] * prefix + list(reversed(moves)) + ["="] * suffix
    hunks = []
    old_at = 0
    new_at = 0
    open_hunk = None
    for move in moves:
        if move == "=":
            if open_hunk != None:
                hunks.append(open_hunk)
                open_hunk = None
            old_at += 1
            new_at += 1
            continue
        if open_hunk == None:
            open_hunk = [old_at, 0, new_at, 0, [], []]
        if move == "-":
            open_hunk[1] += 1
            open_hunk[4].append(old[old_at])
            old_at += 1
        else:
            open_hunk[3] += 1
            open_hunk[5].append(new[new_at])
            new_at += 1
    if open_hunk != None:
        hunks.append(open_hunk)
    for hunk in hunks:
        if hunk[1]:
            hunk[0] += 1
        if hunk[3]:
            hunk[2] += 1
    return hunks

def _hunk_range(start, count):
    return "%d" % start if count == 1 else "%d,%d" % (start, count)

def _clang_format_on_changed_lines(c):
    if c.read("worktree", ".clang-format") == None:
        return []
    ranges = ["--lines=%d:%d" % (start, end) for start, end in c.ranges()]
    command = ["clang-format", "--dry-run", "-Werror", "--assume-filename=" + c.path()]
    # Ranges misalign a trailing comment against its unchanged neighbors, so a file clean as a whole passes too.
    for arguments in [ranges, []]:
        result = c.tool(command + arguments, c.read("index", c.path()) or "")
        if result == None or result[0] == 0:
            return []
    return [c.deny(None, "%s is not clang-format clean on its changed lines;\n" % c.path() +
                         "            run: git clang-format --staged, or clang-format -i %s for the whole file, then restage" % c.path())]

check("clang_format_on_changed_lines", _clang_format_on_changed_lines, trigger = "staged", paths = C_SOURCES)

def _cmake_format_clean(c):
    if c.read("worktree", ".cmake-format.py") == None:
        return []
    result = c.tool(["cmake-format", "-c", ".cmake-format.py", "--check", "-"], c.read("index", c.path()) or "")
    if result == None or result[0] == 0:
        return []
    return [c.deny(None, "%s is not cmake-format clean;\n" % c.path() + "            run: cmake-format -i %s" % c.path())]

check("cmake_format_clean", _cmake_format_clean, trigger = "staged", paths = ["CMakeLists.txt", "*.cmake"])

def _gofmt_clean(c):
    result = c.tool(["gofmt", "-l"], "\n".join(c.lines()).rstrip("\n") + "\n")
    if result == None or result[1].rstrip("\n") == "":
        return []
    return [c.deny(None, "%s is not gofmt clean;\n" % c.path() + "            run: gofmt -w %s" % c.path())]

check("gofmt_clean", _gofmt_clean, trigger = "staged", paths = ["*.go"])

def _rustfmt_clean(c):
    command = c.setting("rustfmt_command") or ""
    toolchain = command.removeprefix("cargo ").removesuffix("fmt").split()
    if not c.changed(["*.rs"]) or c.read("worktree", "Cargo.toml") == None:
        return []
    version = c.tool(["rustfmt"] + toolchain + ["--version"])
    if version == None or version[0] != 0:
        return []
    editions = [re.sub(r"^edition = \"(.*)\"", r"\1", line, 1)
                for line in (c.read("worktree", "Cargo.toml") or "").split("\n") if re.match(r"edition = \"(.*)\"", line)]
    edition = "\n".join(editions).rstrip("\n")
    drifted = ""
    for path in c.changed(["*.rs"]):
        staged = c.read("index", path)
        if staged == None:
            continue
        result = c.tool(["rustfmt"] + toolchain + ["--edition", edition, "--config-path", "rustfmt.toml", "--check"], staged)
        if result != None and result[1].rstrip("\n") != "":
            drifted += " " + path
    if drifted == "":
        return []
    return [c.deny(None, "staged Rust files are not rustfmt clean:%s;\n" % drifted + "            run: %s" % command)]

check("rustfmt_clean", _rustfmt_clean, trigger = "tree")

RUST_LITERAL = "r#*\"|\"|'(\\\\.|[^'\\\\])'|//|/\\*"

def _rust_import_group(root, own):
    if root == "std" or root == "core" or root == "alloc":
        return 0
    return 2 if root == own or root == "crate" or root == "self" or root == "super" else 1

def _rust_use_groups(c):
    own = c.setting("project_include_prefix")
    source = c.lines()
    code = []
    depth = 0
    closer = ""
    raw = False
    for number, line in enumerate(source, 1):
        # A line holding no quote and no slash changes no state: it stays code, or is masked inside a comment or string.
        if not c.has("token", number):
            code.append(" " * len(line) if depth or closer != "" else line)
            continue
        text = line
        masked = ""
        plain = False
        for _ in range(len(line) + 1):
            if text == "":
                break
            if depth:
                found = re.search(r"/\*|\*/", text)
                if not found:
                    break
                depth += 1 if found.group(0) == "/*" else -1
                taken = found.end()
            elif closer != "" and not raw:
                found = re.match(r"([^\"\\]|\\.)*\"", text)
                if not found:
                    break
                closer = ""
                taken = found.end()
            elif closer != "":
                taken = first_index(text, closer)
                if not taken:
                    break
                taken += len(closer) - 1
                closer = ""
            else:
                found = re.search(RUST_LITERAL, text)
                if not found:
                    plain = True
                    break
                masked += text[:found.start()]
                token = found.group(0)
                text = text[found.start():]
                taken = len(token)
                if token == "//":
                    break
                if token == "/*":
                    depth = 1
                elif token.endswith("\""):
                    raw = token.startswith("r")
                    closer = "\"" + token[1:len(token) - 1]
            masked += " " * taken
            text = text[taken:]
        code.append(masked + (text if plain else " " * len(text)))
    total = len(code)
    uses = []
    for line in c.hit_lines("use"):
        found = re.match(r" *(pub(\([^)]*\))? +)?use +(::)?[A-Za-z0-9_]+", code[line - 1])
        if not found:
            continue
        head = found.group(0)
        rest = code[line - 1][len(head):]
        root = re.sub(r"^.*[ :]", "", head, 1)
        end = line
        for _ in range(total):
            if ";" in rest or end >= total:
                break
            end += 1
            rest = code[end - 1]
        start = line
        for _ in range(total):
            if not (start > 1 and re.search(r"\]\s*$", code[start - 2])):
                break
            candidate = start
            nesting = 0
            for _ in range(total):
                if candidate <= 1:
                    break
                candidate -= 1
                nesting += code[candidate - 1].count("]") - code[candidate - 1].count("[")
                if nesting == 0:
                    break
            if not re.match(r"\s*#\[", code[candidate - 1]):
                break
            start = candidate
        uses.append([start, end, len(re.match(" *", head).group(0)), root])
    findings = []
    for index in range(len(uses)):
        start, end, indent, root = uses[index]
        category = _rust_import_group(root, own)
        after = re.sub(r"^\s+|\s+$", "", source[end] if end < total else "")
        following = uses[index + 1] if index + 1 < len(uses) else None
        if (following != None and following[2] == indent and
            not any([re.search(r"[^\s]", source[number - 1]) for number in range(end + 1, following[0])])):
            if _rust_import_group(following[3], own) < category:
                findings.append("%s:%d: order imports as standard library, external crates, own crate" % (c.path(), start))
            if _rust_import_group(following[3], own) != category and end + 1 == following[0]:
                findings.append("%s:%d: separate import groups with a blank line" % (c.path(), end))
        elif end < total and after != "" and after != "}":
            findings.append("%s:%d: add a blank line after the last import" % (c.path(), end))
    if not findings:
        return []
    return [c.deny(findings, "%s breaks the Rust import groups - standard library, external crates, then the own crate, a blank line apart:" % c.path())]

check("rust_use_groups", _rust_use_groups, paths = ["*.rs"], view = "raw", when = "always", patterns = {"token": "[\"'/]", "use": "use +"})

def _awk_number(text):
    """The number awk reads from the front of a field, 0 when it starts with none."""
    found = re.match(r"\s*[+-]?[0-9]+", text)
    return int(found.group(0).strip()) if found else 0

def _ruff_format_on_added_lines(c):
    staged = c.read("index", c.path()) or ""
    result = c.tool(["ruff", "format", "--force-exclude", "--stdin-filename", c.path(), "-"], staged)
    if result == None or result[0] != 0:
        return []
    drift = []
    for start, count, new_start, new_count, removed, inserted in _line_diff_hunks(_text_lines(staged), _text_lines(result[1].rstrip("\n") + "\n")):
        touching = count == 0 and (c.is_added(start) or c.is_added(start + 1))
        if any([c.is_added(line) for line in range(start, start + count)]):
            touching = True
        if touching:
            drift.append("@@ -%s +%s @@" % (_hunk_range(start, count), _hunk_range(new_start, new_count)))
            drift.extend(["-" + line.rstrip("\n") for line in removed] + ["+" + line.rstrip("\n") for line in inserted])
    if not drift:
        return []
    return [c.deny(drift, "%s is not ruff-format clean on its added lines; run: ruff format %s,\n" % (c.path(), c.path()) +
                          "            or edit them as it would:")]

check("ruff_format_on_added_lines", _ruff_format_on_added_lines, trigger = "staged", paths = ["*.py"])

def _ruff_lint_on_added_lines(c):
    result = c.tool(["ruff", "check", "--quiet", "--force-exclude", "--output-format=concise", "--stdin-filename", c.path(), "-"],
                    c.read("index", c.path()) or "")
    if result == None:
        return []
    findings = []
    for line in result[1].split("\n"):
        fields = line.split(":")
        if (len(fields) > 1 and c.is_added(_awk_number(fields[1]))) or (len(fields) > 3 and fields[3] == " invalid-syntax"):
            findings.append(line)
    if not findings:
        return []
    return [c.deny(findings, "%s has ruff lint findings on its added lines; run: ruff check --fix %s,\n" % (c.path(), c.path()) +
                             "            or fix them by hand:")]

check("ruff_lint_on_added_lines", _ruff_lint_on_added_lines, trigger = "staged", paths = ["*.py"])
RUFF_DEBT = "import os\ndef probe(value):\n    return value\n"
example(accepts = "ruff_lint_on_added_lines", path = "python/probe.py", head = source_file("python/probe.py", RUFF_DEBT),
        text = source_file("python/probe.py", RUFF_DEBT + "\n\ndef settled(value):\n    return value\n"))
example(rejects = "ruff_lint_on_added_lines", path = "python/probe.py", head = source_file("python/probe.py", RUFF_DEBT),
        text = source_file("python/probe.py", RUFF_DEBT + "\n\ndef settled(value):\n    return value\n\n\ndef flagged(value):\n    return undefined_value\n"))

def _swift_format_clean(c):
    if c.read("worktree", ".swift-format") == None:
        return []
    paths = c.changed(["*.swift"])
    if not paths:
        return []
    result = c.tool(["swift-format", "lint", "--strict"] + paths)
    if result == None or result[0] == 0:
        return []
    return [c.deny(None, "staged Swift changes are not swift-format clean;\n" + "            run: swift-format -i <files>")]

check("swift_format_clean", _swift_format_clean, trigger = "tree")

def _taplo_clean(c):
    if c.read("worktree", ".taplo.toml") == None:
        return []
    paths = c.changed(["*.toml"])
    if not paths:
        return []
    result = c.tool(["taplo", "fmt", "--check"] + paths)
    if result == None or result[0] == 0:
        return []
    return [c.deny(None, "staged TOML is not taplo clean;\n" + "            run: taplo fmt")]

check("taplo_clean", _taplo_clean, trigger = "tree")

def _dprint_clean(c):
    if c.read("worktree", ".dprint.json") == None:
        return []
    paths = c.changed(["*.json", "*.jsonc", "*.yml", "*.yaml"])
    if not paths:
        return []
    result = c.tool(["dprint", "check"] + paths)
    if result == None or result[0] == 0:
        return []
    return [c.deny(None, "staged JSON or YAML is not dprint clean;\n" + "            run: dprint fmt")]

check("dprint_clean", _dprint_clean, trigger = "tree")

EDITOR_SETTINGS_UNSORTED = """
            [ (if ($path | endswith("settings.json")) then keys_unsorted else empty end),
              (.["cSpell.words"], .recommendations, .unwantedRecommendations | select(. != null)) ]
            | map(select(. != sort_by(ascii_downcase))) | length"""

def _editor_settings_sorted(c):
    text = "\n".join([re.sub(r"^\s*//.*$", "", line, 1) for line in "\n".join(c.lines()).rstrip("\n").split("\n")]) + "\n"
    result = c.tool(["jq", "--arg", "path", c.path(), EDITOR_SETTINGS_UNSORTED], text)
    if result == None or result[1].rstrip("\n") in ["", "0"]:
        return []
    return [c.deny(None, "%s has unsorted top-level keys, cSpell.words or extension recommendations;\n" % c.path() +
                         "            sort them case-insensitively")]

check("editor_settings_sorted", _editor_settings_sorted, paths = [".vscode/settings.json", ".vscode/extensions.json", ".zed/settings.json"])
example(rejects = "editor_settings_sorted", path = ".vscode/settings.json", text = source_file(".vscode/settings.json", r"""{
    "b": 1,
    "a": 2
}
"""))
example(accepts = "editor_settings_sorted", path = ".vscode/extensions.json", text = source_file(".vscode/extensions.json", r"""{
    // Recommended for every contributor.
    "recommendations": ["alpha.one", "Beta.two"]
}
"""))

def _zig_fmt_clean(c):
    drifted = []
    for path in c.changed(["*.zig"]):
        result = c.tool(["zig", "fmt", "--stdin", "--check"], c.read("index", path) or "")
        if result == None:
            return []
        if result[0] != 0:
            drifted.append(path)
    if not drifted:
        return []
    return [c.deny(None, "staged Zig changes are not zig-fmt clean;\n" + "            run: zig fmt %s" % " ".join(drifted))]

check("zig_fmt_clean", _zig_fmt_clean, trigger = "tree")

def _mojo_format_clean(c):
    text = "\n".join(c.lines()).rstrip("\n") + "\n"
    result = c.tool(["mojo", "format", "-q", "-l", "120", "-"], text)
    if result == None or result[0] != 0 or result[1] == text:
        return []
    return [c.deny(None, "%s is not mojo-format clean;\n" % c.path() + "            run: mojo format -l 120 %s" % c.path())]

check("mojo_format_clean", _mojo_format_clean, trigger = "staged", paths = ["*.mojo"])

# endregion Formatters

# region All Files

GENERATED_OUTPUT = ["*.pyc", "*.pyo", "*__pycache__*", "*.egg-info*", ".pytest_cache/*", "wheelhouse/*", "dist/*"]

def _generated_artifacts(c):
    return [c.deny(None, "%s is generated output and must not be committed" % c.path())]

check("generated_artifacts", _generated_artifacts, trigger = "staged", paths = GENERATED_OUTPUT, when = "always")
example(rejects = "generated_artifacts", path = "python/@project_include_prefix@/__pycache__/probe.pyc", text = source_file("python/@project_include_prefix@/__pycache__/probe.pyc", r"""compiled
"""))

def _workflow_names(c):
    nameless = []
    in_jobs = False
    job = ""
    job_line = 0
    job_named = False
    steps_at = 0
    item_at = 0
    pending = 0
    for number, line in enumerate(c.lines(), 1):
        if re.match(r"jobs:\s*$", line):
            in_jobs = True
            continue
        if in_jobs and re.match(r"[^ #]", line):
            in_jobs = False
        if in_jobs and re.match(r"  [A-Za-z_][A-Za-z0-9_-]*:\s*$", line):
            if job != "" and not job_named:
                nameless.append("line %d: job `%s` has no name" % (job_line, job))
            job = line.split()[0][:-1]
            job_line = number
            job_named = False
        if in_jobs and line.startswith("    name:"):
            job_named = True
        if re.match(r"\s*steps:\s*$", line):
            steps_at = line.find("steps:")
            item_at = steps_at + 2
            pending = 0
            continue
        if steps_at:
            first = re.search(r"[^ ]", line)
            indent = first.start() if first else -1
            if re.match(r"\s*(#|$)", line):
                continue
            if indent <= steps_at:
                if pending:
                    nameless.append("line %d: unnamed step" % pending)
                steps_at = 0
                continue
            if indent == item_at and line[item_at:item_at + 2] == "- ":
                if pending:
                    nameless.append("line %d: unnamed step" % pending)
                pending = 0 if re.match(r"\s*- name:", line) else number
            elif pending and indent == item_at + 2 and re.match(r"\s*name:", line):
                pending = 0
    if job != "" and not job_named:
        nameless.append("line %d: job `%s` has no name" % (job_line, job))
    if pending:
        nameless.append("line %d: unnamed step" % pending)
    if not nameless:
        return []
    return [c.deny(nameless, "%s has CI jobs or steps without a name - the Actions UI and required\n" % c.path() +
                             "            checks reference them by it, so every job and step must carry one:")]

check("workflow_names", _workflow_names, paths = [".github/workflows/*.yml", ".github/workflows/*.yaml"])
example(rejects = "workflow_names", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: ubuntu-latest
    steps:
      - run: echo probe
"""))

# A toolchain package as one whole token: GCC under its apt and dnf names, Clang, lld, LLVM, libc++, build-essential and
# the cross toolchains with their sysroots; a Homebrew formula may carry its `@` version.
TOOLCHAIN_PACKAGE = (r"\s((gcc|g\+\+|clang|lld|llvm)(-[0-9]+)?|(gcc|g\+\+)(-[0-9]+)?-multilib|gcc-c\+\+|gcc-toolset-[^\s;&|]*|" +
                     r"libc\+\+[^\s;&|]*|build-essential|crossbuild-essential-[^\s;&|]+|libc6-dev-[^\s;&|]*-cross|" +
                     r"(gcc|g\+\+|binutils)-[^\s;&|]*linux-gnu[^\s;&|]*)([:=@][^\s;&|]*)?(\s|$)")
INSTALL_COMMAND = r"\b(apt|apt-get|dnf|yum|brew)(\s+-[^\s;&|]+)*\s+install"
INSTALLED_TOOLCHAIN = INSTALL_COMMAND + r"[^;&|]*?" + TOOLCHAIN_PACKAGE
TOOLCHAIN_DIRECTORY = r"(llvm|clang|gcc|toolchain|sysroot|/opt/compiler|(cuda|rocm)[^/\s]*/bin)"
# A toolchain directory written to GITHUB_PATH, anywhere in LD_LIBRARY_PATH, or first or last in PATH.
REPOINTED_TOOLCHAIN = (TOOLCHAIN_DIRECTORY + r"\S*\s*>>\s*\S?\$\{?(env:)?GITHUB_PATH|" +
                       r"\bLD_LIBRARY_PATH\s*[=:]\s*\S*" + TOOLCHAIN_DIRECTORY + "|" +
                       r"\bPATH=(\S?[^:\s]*" + TOOLCHAIN_DIRECTORY + r"|\S*:[^:\s]*" + TOOLCHAIN_DIRECTORY + r"[^:\s]*(\s|$))")
COMPILER_FLAG = r"-D\s*CMAKE_(C|CXX)_COMPILER(:[A-Z]+)?="
COMPILER_VARIABLE = r"^\s+(CC|CXX)\s*:|\b(CC|CXX)="
# One `key: value` of a matrix line or include entry, the value a flow list or a scalar up to the next comma or brace.
MATRIX_ENTRY = r"([A-Za-z_][A-Za-z0-9_-]*):\s*(\[[^\]]*\]|[^,{}\s][^,{}]*)"

def _linux_job_lines(job):
    """The lines a workflow job denies when it may run on Linux: in a container, or when its runner label, the literal
    values of the matrix key it names, or the quoted results of its expression include one naming neither macOS, Xcode
    nor Windows."""
    if job == None:
        return []
    runs_on = job["runs_on"]
    keyed = re.match(r"\$\{\{\s*matrix\.([A-Za-z0-9_-]+)\s*\}\}", runs_on)
    if keyed:
        labels = job["matrix"].get(keyed.group(1), [])
    elif "${{" in runs_on:
        labels = [found.group(2) for found in re.finditer(r"(&&|\|\|)\s*'([^']*)'", runs_on)]
    else:
        labels = runs_on.strip("[]").split(",")
    linux = job["container"]
    for label in labels:
        name = label.strip(" \"'").lower()
        linux = linux or (name != "" and not "$" in name and re.match("(macos|xcode|windows)", name) == None)
    if not linux:
        return []
    return job["lines"] + (job["flags"] if job["chooses_compiler"] else [])

def _workflows_choose_toolchains_once(c):
    denied = []
    job = None
    in_jobs = False
    job_indent = 0
    installing = False
    for number, line in enumerate(c.lines(), 1):
        if re.match(r"\s*(#|$)", line):
            continue
        indent = len(line) - len(line.lstrip(" "))
        if job == None or indent == 0 or (in_jobs and indent <= job_indent):
            denied += _linux_job_lines(job)
            job = {"lines": [], "flags": [], "chooses_compiler": False, "runs_on": "", "container": False, "matrix": {},
                   "key_indent": 0, "matrix_indent": 0}
            if indent == 0:
                in_jobs = re.match(r"jobs:\s*(#.*)?$", line) != None
                job_indent = 0
        elif in_jobs and job_indent == 0:
            job_indent = indent
        elif job["key_indent"] == 0:
            job["key_indent"] = indent
        key = re.match(r"\s*(runs-on|container):(.*)", line) if indent == job["key_indent"] else None
        if key and key.group(1) == "container":
            job["container"] = True
        elif key:
            job["runs_on"] = key.group(2).strip()
        if indent <= job["matrix_indent"]:
            job["matrix_indent"] = 0
        if job["matrix_indent"]:
            for entry in re.finditer(MATRIX_ENTRY, line):
                job["matrix"][entry.group(1)] = job["matrix"].get(entry.group(1), []) + entry.group(2).strip("[]").split(",")
        if re.match(r"\s*matrix:\s*$", line):
            job["matrix_indent"] = indent
        continued = installing and re.match(r"[^;&|]*?" + TOOLCHAIN_PACKAGE, line) != None
        installed = re.search(INSTALLED_TOOLCHAIN, line)
        # apt, dnf and yum run only on Linux, whatever the job's runner; brew and the paths count only on Linux jobs.
        if c.is_added(number) and (continued or (installed != None and installed.group(1) != "brew")):
            denied.append(number)
        elif c.is_added(number) and (installed != None or re.search(REPOINTED_TOOLCHAIN, line) != None):
            job["lines"].append(number)
        if c.is_added(number) and re.search(COMPILER_FLAG, line) != None:
            job["flags"].append(number)
        job["chooses_compiler"] = job["chooses_compiler"] or re.search(COMPILER_VARIABLE, line) != None
        # A backslash keeps the install's package list going on the next line.
        opened = re.search(INSTALL_COMMAND + r"[^;&|]*\\$", line)
        installing = (opened != None and opened.group(1) != "brew") or (installing and re.match(r"[^;&|]*\\$", line) != None)
    denied += _linux_job_lines(job)
    if not denied:
        return []
    return [c.deny(sorted(denied), "%s installs or re-points a toolchain in a CI row; toolchains come from the FatWheels\n" % c.path() +
                                   "            image, chosen once through the image default or CC and CXX:")]

check("workflows_choose_toolchains_once", _workflows_choose_toolchains_once,
      paths = [".github/workflows/*.yml", ".github/workflows/*.yaml"],
      patterns = {"package": TOOLCHAIN_PACKAGE, "flag": COMPILER_FLAG, "path": REPOINTED_TOOLCHAIN})
example(rejects = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: ubuntu-latest
    steps:
      - name: Install
        run: sudo apt-get update && sudo apt-get install -y ninja-build clang-23 lld-23 libc++-23-dev libc++abi-23-dev
"""))
example(rejects = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: ubuntu-latest
    steps:
      - name: Install
        run: |
          apt-get install -y --no-install-recommends cmake qemu-user \
            gcc-15-powerpc64le-linux-gnu g++-15-powerpc64le-linux-gnu
"""))
example(accepts = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: ubuntu-latest
    steps:
      - name: Install
        run: |
          sudo apt-get install -y liburing-dev libjemalloc-dev libibverbs-dev
          gcc --version
"""))
example(accepts = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: ubuntu-latest
    steps:
      - name: Install
        run: |
          sudo apt-get install -y liburing-dev && \
            clang-23 --version
"""))
example(rejects = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: ubuntu-latest
    env:
      CC: clang-23
      CXX: clang++-23
    steps:
      - name: Configure
        run: cmake --preset release -D CMAKE_C_COMPILER=clang-23 -D CMAKE_CXX_COMPILER=clang++-23
"""))
example(rejects = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: ubuntu-latest
    steps:
      - name: Choose
        run: echo "CC=gcc-16" >> "$GITHUB_ENV"
      - name: Configure
        run: cmake --preset release -DCMAKE_C_COMPILER="$CC"
"""))
example(accepts = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  chosen:
    name: Chosen
    runs-on: ubuntu-latest
    env:
      CC: clang-23
    steps:
      - name: Configure
        run: cmake --preset release
  flagged:
    name: Flagged
    runs-on: ubuntu-latest
    steps:
      - name: Configure
        run: cmake --preset release -D CMAKE_C_COMPILER=clang-23
"""))
example(accepts = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: ubuntu-latest
    env:
      CC: clang-23
      CXX: clang++-23
    steps:
      - name: Configure
        run: cmake --preset cuda -D CMAKE_C_COMPILER_TARGET=aarch64-linux-gnu -D CMAKE_CUDA_HOST_COMPILER="$CXX"
"""))
example(rejects = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: ubuntu-latest
    steps:
      - name: Point
        run: echo "/usr/local/cuda-13.4/bin" >> $GITHUB_PATH
"""))
example(rejects = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: ubuntu-latest
    steps:
      - name: Point
        run: echo "LD_LIBRARY_PATH=/opt/rh/gcc-toolset-15/root/usr/lib64:$LD_LIBRARY_PATH" >> "$GITHUB_ENV"
"""))
example(accepts = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: ubuntu-latest
    steps:
      - name: Point
        run: |
          echo "$HOME/.wasmtime/bin" >> "$GITHUB_PATH"
          echo "$RUNNER_TEMP/doxygen-1.18.0/bin" >> "$GITHUB_PATH"
"""))
example(accepts = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: ubuntu-latest
    steps:
      - name: Link
        run: LD_LIBRARY_PATH="$RUNNER_TEMP/prefix/lib" clang-23 -o consumer consumer.c -L "$RUNNER_TEMP/prefix/lib"
"""))
example(rejects = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: ubuntu-latest
    steps:
      - name: Install
        run: sudo apt-get install -y build-essential llvm-23 g++-multilib libc6-dev-arm64-cross
"""))
example(accepts = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: ubuntu-latest
    steps:
      - name: Install
        run: sudo apt-get install -y llvm-23-dev libclang-23-dev liburing-dev
"""))
example(rejects = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: ubuntu-latest
    steps:
      - name: Build
        run: export PATH="/usr/lib/llvm-23/bin:$PATH"
"""))
example(rejects = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: ubuntu-latest
    steps:
      - name: Build
        run: PATH=$PATH:/opt/rh/gcc-toolset-15/root/usr/bin cmake --build build
"""))
example(accepts = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: ubuntu-latest
    steps:
      - name: Build
        run: |
          export PATH="$HOME/.cargo/bin:$PATH"
          cmake -B build -D CMAKE_PREFIX_PATH=/usr/lib/llvm-23
"""))
example(accepts = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: xcode-27
    steps:
      - name: Install
        run: |
          brew install llvm
          echo "$(brew --prefix llvm)/bin" >> "$GITHUB_PATH"
"""))
example(rejects = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: ubuntu-26.04
    steps:
      - name: Install
        run: brew install llvm@21
"""))
example(rejects = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: ${{ matrix.os }}
    strategy:
      matrix:
        os: [macos-26, ubuntu-26.04]
    steps:
      - name: Install
        run: brew install llvm
"""))
example(accepts = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: ${{ matrix.runner }}
    strategy:
      matrix:
        include:
          - { name: macOS, runner: macos-26 }
          - name: Windows
            runner: windows-2025
    env:
      CC: clang
    steps:
      - name: Install
        run: brew install llvm
      - name: Configure
        run: cmake -B build -D CMAKE_C_COMPILER=clang
"""))
example(rejects = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: ${{ matrix.arch == 'arm64' && 'ubuntu-26.04-arm' || 'ubuntu-26.04' }}
    strategy:
      matrix:
        arch: [arm64, x86_64]
    env:
      CC: clang-23
    steps:
      - name: Configure
        run: cmake --preset release -D CMAKE_C_COMPILER="$CC"
"""))
example(rejects = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: ${{ inputs.runner }}
    container: debian:trixie
    steps:
      - name: Point
        run: echo /usr/lib/llvm-23/bin >> "$GITHUB_PATH"
"""))
example(rejects = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: macos-26
    steps:
      - name: Install on Linux
        if: runner.os == 'Linux'
        run: sudo apt-get update && sudo apt-get install -y clang lld ninja-build
"""))
example(rejects = "workflows_choose_toolchains_once", path = ".github/workflows/probe.yml", text = source_file(".github/workflows/probe.yml", r"""name: Probe
on: push
jobs:
  probe:
    name: Probe
    runs-on: ubuntu-26.04
    container: rockylinux:9
    steps:
      - name: Install
        run: yum install -y gcc-c++ make
"""))

# A compiler version in a build file pins every developer and CI row to one install; build files name unversioned
# tools, and CC, CXX or CMAKE_<LANG>_COMPILER choose the version.
VERSIONED_COMPILER = r"(^|[^\w.-])(clang|clang\+\+|gcc|g\+\+|lld|ld\.lld|llvm-[a-z]+|[a-z0-9_]+-linux-gnu[a-z]*-(gcc|g\+\+))-[0-9]+([^\w.]|$)"

check("build_files_name_no_compiler_version", paths = ["CMakePresets.json", "*CMakeLists.txt", "*.cmake"], view = "raw",
      patterns = {"versioned": VERSIONED_COMPILER},
      message = "{path} names a compiler version; build files name unversioned tools, such as `clang` or\n" +
                "            `<triple>-gcc`, and CC, CXX or CMAKE_<LANG>_COMPILER choose the version:")
example(rejects = "build_files_name_no_compiler_version", path = "cmake/probe.cmake", text = source_file("cmake/probe.cmake", r"""find_program(probe_clang_ NAMES clang-23 clang REQUIRED)
"""))
example(rejects = "build_files_name_no_compiler_version", path = "CMakePresets.json", text = source_file("CMakePresets.json", r"""{
    "cacheVariables": {
        "CMAKE_CXX_COMPILER": "aarch64-linux-gnu-g++-16"
    }
}
"""))
example(accepts = "build_files_name_no_compiler_version", path = "cmake/probe.cmake", text = source_file("cmake/probe.cmake", r"""find_program(probe_clang_ NAMES clang REQUIRED)
find_program(probe_gcc_ NAMES aarch64-linux-gnu-gcc REQUIRED)
"""))
example(accepts = "build_files_name_no_compiler_version", path = "CMakeLists.txt", text = source_file("CMakeLists.txt", r"""if (CMAKE_CXX_COMPILER_VERSION VERSION_LESS 15)
    message(FATAL_ERROR "GCC 15 or newer")
endif ()
"""))

# Raw flags in a preset clobber the `_INIT` flags a toolchain file sets for its target, so presets name project options,
# and each project's CMake turns them into target flags.
check("presets_set_options_only", paths = ["CMakePresets.json"], view = "raw",
      patterns = {"raw": r"\"CMAKE_[A-Z_]*(_FLAGS|_FLAGS_[A-Z]+|_STANDARD_LIBRARIES)\"\s*:"},
      message = "{path} sets raw compiler or linker flags in a preset; name a project option instead,\n" +
                "            and turn it into target flags in the project's CMake:")
example(rejects = "presets_set_options_only", path = "CMakePresets.json", text = r"""{
    "cacheVariables": {
        "CMAKE_CXX_FLAGS": "-pthread"
    }
}
""")
example(rejects = "presets_set_options_only", path = "CMakePresets.json", text = r"""{
    "cacheVariables": {
        "CMAKE_EXE_LINKER_FLAGS": "-Wl,--max-memory=4294967296"
    }
}
""")
example(accepts = "presets_set_options_only", path = "CMakePresets.json", text = r"""{
    "cacheVariables": {
        "CMAKE_BUILD_TYPE": "Release",
        "PROBE_MARCH": "v128relaxed"
    }
}
""")

def _toolchain_files_document_usage(c):
    lines = c.lines()
    header = []
    for line in lines:
        if not line.startswith("#"):
            break
        header.append(line)
    fences = [line for line in header if line.strip() == "# ~~~"]
    if len(header) > 2 and re.match(r"# \S", header[0]) and len(fences) >= 2:
        return []
    return [c.deny([1], "%s lacks its opening one-line summary and its `# ~~~` block of the commands a developer\n" % c.path() +
                        "            runs: install or locate the SDK, the variable the file reads, configure, build, test:")]

check("toolchain_files_document_usage", _toolchain_files_document_usage, paths = ["cmake/toolchain-*.cmake"], view = "raw")
example(rejects = "toolchain_files_document_usage", path = "cmake/toolchain-probe.cmake", text = r"""# A probe target, run under QEMU.
set(CMAKE_SYSTEM_NAME Linux)
""")
example(accepts = "toolchain_files_document_usage", path = "cmake/toolchain-probe.cmake", text = r"""# A probe target, run under QEMU.
#
# ~~~
#   sudo apt install crossbuild-essential-arm64 qemu-user
#   cmake -B build_probe -D CMAKE_TOOLCHAIN_FILE=cmake/toolchain-probe.cmake
#   cmake --build build_probe
# ~~~
set(CMAKE_SYSTEM_NAME Linux)
""")

def _toolchain_files_name_no_project(c):
    prefix = c.setting("project_name").upper() + "_"
    named = [number for number, line in enumerate(c.lines(), 1)
             if c.is_added(number) and not line.lstrip().startswith("#") and
             re.search(r"(^|[^A-Za-z0-9_])" + prefix + r"[A-Z0-9]", line)]
    if not named:
        return []
    return [c.deny(named, "%s names this project's %s options; a toolchain file states one target for any project,\n" % (c.path(), prefix) +
                          "            and presets or the project's CMake set its options:")]

check("toolchain_files_name_no_project", _toolchain_files_name_no_project, paths = ["cmake/toolchain-*.cmake"], view = "raw")
example(rejects = "toolchain_files_name_no_project", path = "cmake/toolchain-probe.cmake", text = r"""# A probe target.
#
# ~~~
#   cmake -B build_probe -D CMAKE_TOOLCHAIN_FILE=cmake/toolchain-probe.cmake
# ~~~
message(STATUS "${PROBE_MARCH}")
""", settings = {"project_name": "Probe"})
example(accepts = "toolchain_files_name_no_project", path = "cmake/toolchain-probe.cmake", text = r"""# A probe target.
#
# ~~~
#   cmake -B build_probe -D CMAKE_TOOLCHAIN_FILE=cmake/toolchain-probe.cmake
# ~~~
set(CMAKE_SYSTEM_PROCESSOR wasm32)
""", settings = {"project_name": "Probe"})

BANNER_PATHS = ["*.c", "*.h", "*.cc", "*.cpp", "*.cxx", "*.hpp", "*.hxx", "*.cu", "*.cuh", "*.hip", "*.metal", "*.pml",
                "*.py", "*.pyi", "*.pyx", "*.rs", "*.go", "*.zig", "*.mojo", "*.js", "*.mjs", "*.cjs", "*.ts", "*.mts",
                "*.tsx", "*.swift", "*.java", "*.kt", "*.cs", "*.toml", "*.yml", "*.yaml", "*.cmake", "*CMakeLists.txt",
                "*.sh"]
BANNER_STROKE = "(─|━|┄|┅|┈|┉|╌|╍|═)"
BANNER_RUN = r"(---+|===+|####+|////+|\*\*\*+|" + BANNER_STROKE + BANNER_STROKE + BANNER_STROKE + "+)"
BANNER_MARKER = r"^(#|//|/\*|\*|--|;)[!/*<]?[ \t]*"
BANNER_PRINTED = "(----+|====+|####+|" + BANNER_STROKE + BANNER_STROKE + BANNER_STROKE + "+)"
BANNER_LITERAL = "[\"'][ \t]*" + BANNER_PRINTED + "|" + BANNER_PRINTED + "[ \t]*[\"']"

def _banners(c):
    lines = c.lines()
    rulers = []
    for line in added_hit_lines(c, ["run"]):
        text = re.sub(r"[ \t\r]+$", "", re.sub(r"^[ \t]+", "", lines[line - 1], 1), 1)
        if text == "---" and re.search(r"\.ya?ml$", c.path()):
            continue
        if (re.search("^" + BANNER_RUN + "([ \t].*[ \t]" + BANNER_RUN + ")?$", text) or
            re.search(BANNER_MARKER + BANNER_RUN + r"[ \t]*(\*/)?([ \t]|$)", text) or
            (re.search(BANNER_MARKER, text) and re.search("[ \t]" + BANNER_RUN + r"[ \t]*(\*/)?$", text)) or
            (re.search(BANNER_LITERAL, text) and not "|" in text)):
            rulers.append(line)
    if not rulers:
        return []
    return [c.deny(rulers, "%s adds a banner ruler; name a section with #pragma region or # region, or a plain sentence:" % c.path())]

check("banners", _banners, paths = BANNER_PATHS, view = "raw", patterns = {"run": BANNER_RUN})
example(rejects = "banners", path = "scripts/probe.sh", text = source_file("scripts/probe.sh", r"""# ----
echo probe
"""))
example(rejects = "banners", path = "scripts/probe.sh", text = source_file("scripts/probe.sh", r"""# ==== Probes ====
echo probe
"""))
example(rejects = "banners", path = "probe.toml", text = source_file("probe.toml", r"""# ── Probes ──────────────────
[probe]
name = "probe"
"""))
example(rejects = "banners", path = "python/probe.py", text = source_file("python/probe.py", r"""# ════════════════════════════
"""))
example(accepts = "banners", path = "config/probe.yml", text = source_file("config/probe.yml", r"""---
probe: key -> slot
"""))
example(accepts = "banners", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""#pragma region Probes

/** Maps a key → its row. */
inline int probe(int key) noexcept { return key; }

/** Maps a key → its second row. */
inline int second(int key) noexcept { return key; }

/** Maps a key → its third row. */
inline int third(int key) noexcept { return key; }

/** Maps a key → its fourth row. */
inline int fourth(int key) noexcept { return key; }

/** Maps a key → its fifth row. */
inline int fifth(int key) noexcept { return key; }

/** Maps a key → its sixth row. */
inline int sixth(int key) noexcept { return key; }

/** Maps a key → its seventh row. */
inline int seventh(int key) noexcept { return key; }

/** Maps a key → its eighth row. */
inline int eighth(int key) noexcept { return key; }

/** Maps a key → its ninth row. */
inline int ninth(int key) noexcept { return key; }

/** Maps a key → its tenth row. */
inline int tenth(int key) noexcept { return key; }

/** Maps a key → its last row. */
inline int last(int key) noexcept { return key; }

#pragma endregion Probes
"""))
example(accepts = "banners", path = "docs/probe.md", text = source_file("docs/probe.md", r"""| Column |
| ------ |
"""))
example(rejects = "banners", path = "scripts/moved.sh", head = "echo settled\n", text = "# ----\necho settled\n")

check("formatter_toggles_absent", view = "raw", patterns = {"toggle": r"^\s*(//\s*clang-format\s+(on|off)|#\s*cmake-format:\s*(on|off))\s*$"},
      message = "{path} disables a formatter in-band;\n" +
                "            teach .clang-format or .cmake-format.py the construct instead of fencing a region off:")
example(rejects = "formatter_toggles_absent", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""// clang-format off
int probe(void);
"""))

def _single_space_between_sentences(c):
    lines = c.lines(view = "prose")
    # The marker goes first, as the `!` of a `//!` doc line ends no sentence.
    doubled = [line for line in added_hit_lines(c, ["doubled"]) if not c.has("waived", line) and
               re.search(r"[.!?]  +[A-Z]", re.sub(r"^\s*(//[/!]?|#|\*)", "", lines[line - 1], 1))]
    if not doubled:
        return []
    return [c.deny(doubled, "%s double-spaces between sentences;\n" % c.path() + "            use a single space after . ! or ?:")]

check("single_space_between_sentences", _single_space_between_sentences, view = "prose",
      patterns = {"doubled": r"[.!?]  +[A-Z]", "waived": "nk-nolint: spacing"})
example(accepts = "single_space_between_sentences", path = "rust/probe.rs",
        text = source_file("rust/probe.rs", "/// Reads the settings.\n///\n/// ```text\n//!     Variable    Default\n/// ```\npub fn probe() {}\n"))
example(rejects = "single_space_between_sentences", path = "docs/probe.txt", text = source_file("docs/probe.txt", r"""One sentence.  Two sentences.
"""))
example(accepts = "single_space_between_sentences", path = "docs/probe.txt", text = source_file("docs/probe.txt", r"""One sentence. Two sentences.
"""))
example(accepts = "single_space_between_sentences", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""inline char const *probe_reply() { return "Done.  Next"; }
inline char const *probe_cases() {
    return R"json([
{"comment": "rearrangements OK?  How about one level down"}
])json";
}
"""))
example(accepts = "single_space_between_sentences", path = "python/dlpack.h", text = r"""// ----------------------------------------------------------------------
#define DLPACK_DLL  /* exported */
""", settings = {"judging_exempt": ["python/dlpack.h"]})

check("citation_unversioned", paths = ["CITATION.cff"], view = "raw", patterns = {"version": "^version:"},
      message = "CITATION.cff carries no version; the concept DOI spans every release.")
example(rejects = "citation_unversioned", path = "CITATION.cff", text = "cff-version: 1.2.0\nversion: 1.0.0\n")
example(accepts = "citation_unversioned", path = "CITATION.cff", text = "cff-version: 1.2.0\ntitle: Probe\n")

# endregion All Files

# region Shared Bindings

BINDING_DIRECTORIES = ["python", "javascript", "rust", "golang", "csharp", "java", "swift", "zig", "mojo", "wolfram", "cpp"]
BINDING_BRACED = [".c", ".h", ".cpp", ".hpp", ".cc", ".rs", ".go", ".swift", ".zig", ".ts", ".mts", ".js", ".mjs", ".cjs", ".java", ".kt", ".cs"]
BINDING_HASHED = [".py", ".pyi", ".mojo"]
SDK_BINDING_SOURCES = within(BINDING_DIRECTORIES, BINDING_BRACED + BINDING_HASHED)
BINDING_TESTS = ["*[Tt]est*"]
# CPython's free-threaded guard around a caller-owned sequence's items, and the thread pin cgo calls need.
BINDING_LOCKS_INHERENT = r"Py_(BEGIN|END)_CRITICAL_SECTION_SEQUENCE_FAST|runtime\.(Lock|Unlock)OSThread\("
BINDING_LOCKS = (r"\b(RW|Py)?Mutex\b|\b(RwLock|Condvar|NSLock|NSRecursiveLock|NSCondition|OSAllocatedUnfairLock|ReentrantLock|" +
                 r"ReentrantReadWriteLock|StampedLock|SpinLock)\b|\bsynchronized\b|\block\s*\(|\.(R|Try)?Lock[A-Za-z]*\(|\bsync\.Cond\b|" +
                 r"\bthreading\.(R?Lock|Condition)\b|\bstd::(recursive_|shared_|timed_)*mutex\b|" +
                 r"\bstd::(lock_guard|unique_lock|scoped_lock|shared_lock|condition_variable)|\bpthread_(mutex|rwlock|spin|cond)_|" +
                 r"\buv_(mutex|rwlock|cond)_|\bos_unfair_lock|\bPy_(BEGIN|END)_CRITICAL_SECTION")
LIBRARY_HEADERS = within(["include"], [".h", ".hpp", ".cuh", ".hip"])
LIBRARY_SOURCES = within(["src"], [".h", ".hpp", ".c", ".cpp", ".cu", ".cuh", ".hip"]) + within(["include"], [".h", ".hpp", ".cuh", ".hip", ".metal"])
POOL_SPAWNS = r"(^|[^A-Za-z0-9_])fu_(pool_new|pool_spawn[A-Za-z0-9_]*|topology_new)\s*\("

def binding_added_code(c):
    """A binding source's code with comments and literal contents blanked, and its added lines behind the diff's `+`."""
    if any([c.path().endswith(extension) for extension in BINDING_HASHED]):
        code = [re.sub("#.*$", "", line, 1) for line in c.lines()]
    else:
        code = blank(blank(c.lines(), "literals"), "comments")
    return ["+" + code[number - 1] for number in c.added() if number <= len(code)], code

def _binding_locks_absent(c):
    if not c.setting("shared_bindings"):
        return []
    added, _ = binding_added_code(c)
    locks = [line for line in [re.sub(BINDING_LOCKS_INHERENT, "", line) for line in added] if re.search(BINDING_LOCKS, line)]
    if not locks:
        return []
    return [c.deny(locks, "%s locks in a binding; let the call's one owner poll its atomic outcome, and forward\n" % c.path() +
                          "            whatever the C library answers any other caller:")]

check("binding_locks_absent", _binding_locks_absent, paths = SDK_BINDING_SOURCES, exclude = BINDING_TESTS, patterns = {"lock": BINDING_LOCKS})
example(rejects = "binding_locks_absent", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""pub struct Callbacks {
    panic: Mutex<Option<u32>>,
}
"""), settings = {"shared_bindings": True})
example(rejects = "binding_locks_absent", path = "swift/Probe.swift", text = source_file("swift/Probe.swift", r"""let guard = NSLock()
"""), settings = {"shared_bindings": True})
example(rejects = "binding_locks_absent", path = "golang/probe.go", text = source_file("golang/probe.go", r"""package probe

var guard sync.RWMutex
"""), settings = {"shared_bindings": True})
example(rejects = "binding_locks_absent", path = "java/Probe.java", text = source_file("java/Probe.java", r"""public synchronized void close() {}
"""), settings = {"shared_bindings": True})
example(rejects = "binding_locks_absent", path = "csharp/Probe.cs", text = source_file("csharp/Probe.cs", r"""lock (this.outputs)
{
    this.settled = true;
}
"""), settings = {"shared_bindings": True})
example(rejects = "binding_locks_absent", path = "python/probe.py", text = source_file("python/probe.py", r"""import threading

guard = threading.Lock()
"""), settings = {"shared_bindings": True})
example(rejects = "binding_locks_absent", path = "python/probe.c", text = source_file("python/probe.c", r"""#define probe_guard_begin_(object) Py_BEGIN_CRITICAL_SECTION(object)
"""), settings = {"shared_bindings": True})
example(rejects = "binding_locks_absent", path = "wolfram/probe.cpp", text = source_file("wolfram/probe.cpp", r"""inline std::mutex probe_guard;
"""), settings = {"shared_bindings": True})
example(accepts = "binding_locks_absent", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""/// The call's outcome, polled by its one owner; nothing here takes a Mutex.
pub struct Outcome {
    status: AtomicU32,
}
"""), settings = {"shared_bindings": True})
example(accepts = "binding_locks_absent", path = "python/probe.c", text = source_file("python/probe.c", r"""static void probe_wait(PyObject* sequence) {
    Py_BEGIN_CRITICAL_SECTION_SEQUENCE_FAST(sequence);
    Py_END_CRITICAL_SECTION_SEQUENCE_FAST();
    Py_BEGIN_ALLOW_THREADS;
    Py_END_ALLOW_THREADS;
}
"""), settings = {"shared_bindings": True})
example(accepts = "binding_locks_absent", path = "golang/probe.go", text = source_file("golang/probe.go", r"""package probe

func call() {
	var pinner runtime.Pinner
	defer pinner.Unpin()
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
}
"""), settings = {"shared_bindings": True})
example(accepts = "binding_locks_absent", path = "golang/probe_test.go", text = source_file("golang/probe_test.go", r"""package probe

var guard sync.Mutex
"""), settings = {"shared_bindings": True})
example(rejects = "binding_locks_absent", path = "javascript/probe.c", text = source_file("javascript/probe.c", r"""static uv_mutex_t probe_guard;
"""), settings = {"shared_bindings": True})

def _caught_without_rethrow(c, code):
    """Reports each added `catch` of a broad exception whose block never throws, as the Java, Kotlin and C# rule reads it."""
    reports = []
    caught = 0
    caught_text = ""
    kept = ""
    depth = 0
    braced = False
    for number, line in enumerate(code, 1):
        if caught:
            text = line
        elif re.search(r"catch\s*\((final\s+)?([A-Za-z_][A-Za-z0-9_]*\s*:\s*)?(Throwable|(Runtime)?Exception|Error)[\s|)]", line):
            caught = number
            caught_text = line
            kept = ""
            depth = 0
            braced = False
            text = re.sub(r".*catch\s*\([^)]*\)", "", line, 1)
        else:
            continue
        kept += "\n" + text
        opens = text.count("{")
        braced = braced or opens > 0
        depth += opens - text.count("}")
        if braced and depth <= 0:
            if not re.search(r"(^|[^A-Za-z0-9_])throw[\s;(]", kept) and c.is_added(caught):
                reports.append("line %d: %s" % (caught, caught_text))
            caught = 0
    return reports

def _binding_callbacks_never_raise(c):
    if not c.setting("shared_bindings"):
        return []
    path = c.path()
    added, code = binding_added_code(c)
    grep = lambda pattern: [line for line in added if re.search(pattern, line)]
    under = lambda directory, extensions: path.startswith(directory + "/") and any([path.endswith(extension) for extension in extensions])
    raising = []
    if path.endswith(".swift"):
        raising = grep(r"(typealias\s.*=|@Sendable|@escaping)\s*(@[A-Za-z]+\s+)*\(\s*[^()\s][^()]*\)\s*(async\s+)?throws\b")
    elif path.endswith(".zig"):
        raising = grep(r"\bfn\s*\(([^()]|\([^()]*\))*\)\s*(callconv\([^()]*\)\s*)?([A-Za-z_][A-Za-z0-9_.]*)?!")
    elif path.endswith(".mojo"):
        raising = grep(r"\bdef\(([^()]|\([^()]*\))*\)\s*(thin\s+)?(abi\(\"C\"\)\s+)?raises\b|\babi\(\"C\"\)\s+raises\b")
    elif under("cpp", [".hpp", ".cpp"]):
        raising = [line for line in grep(
            r"\bstd::(move_only_|copyable_)?function\s*<|\busing\s+[A-Za-z0-9_]*(callback|handler|predicate|progress|lookup)[A-Za-z0-9_]*\s*=[^;]*\)\s*;|" +
            r"\btypedef[^;]*\(\s*\*\s*[A-Za-z0-9_]*(callback|handler|predicate|progress|lookup)[A-Za-z0-9_]*\s*\)\s*\([^;]*\)\s*;")
            if not re.search(r"\bnoexcept\b|\bdecltype\b", line)]
    elif under("wolfram", [".c", ".h"]):
        raising = grep(r"(->|\.)\s*(callLibraryCallbackFunction|evaluateExpression|Message)\s*\(")
    elif path.endswith(".rs"):
        raising = grep(r"\b(catch|resume)_unwind\b")
    elif path.endswith(".go"):
        raising = grep(r"\brecover\(\)")
    elif under("python", [".c", ".h", ".cpp", ".hpp"]):
        raising = grep(r"\bPyErr_(SetRaisedException|Restore)\s*\((Py_NewRef\()?[A-Za-z_][A-Za-z0-9_]*(->|\.)")
    elif under("javascript", [".c", ".h", ".cpp", ".hpp"]):
        raising = ["line %d: %s" % (number, code[number - 1]) for number in range(1, len(code) + 1)
                   if c.is_added(number) and "napi_get_and_clear_last_exception" in code[number - 1] and
                   not "napi_fatal_exception" in "".join(code[number - 1:number + 2])]
    elif path.endswith(".java") or path.endswith(".kt") or path.endswith(".cs"):
        raising = _caught_without_rethrow(c, code)
    if not raising:
        return []
    return [c.deny(raising, "%s lets a binding callback raise or keeps an exception to raise later; declare callbacks\n" % path +
                            "            non-throwing in a typed binding, or report through the unraisable hook and cancel in a dynamic one:")]

check("binding_callbacks_never_raise", _binding_callbacks_never_raise, paths = SDK_BINDING_SOURCES, exclude = BINDING_TESTS)
example(rejects = "binding_callbacks_never_raise", path = "swift/Probe.swift", text = source_file("swift/Probe.swift", r"""public typealias Progress = @Sendable (_ completed: Int, _ total: Int) throws(Error) -> Bool
"""), settings = {"shared_bindings": True})
example(accepts = "binding_callbacks_never_raise", path = "swift/Probe.swift", text = source_file("swift/Probe.swift", r"""func submitted(_ read: @escaping () throws(Error) -> Int) throws(Error) -> Int { try read() }
"""))
example(accepts = "binding_callbacks_never_raise", path = "swift/Probe.swift", text = source_file("swift/Probe.swift", r"""public typealias Progress = @Sendable (_ completed: Int, _ total: Int) -> Bool

public func open(path: String, progress: Progress) throws(Error) -> Index { try Index(path: path) }

func withBytes<Result>(_ body: (UnsafeRawBufferPointer) throws(Error) -> Result) rethrows -> Result { try body(bytes) }
"""), settings = {"shared_bindings": True})
example(rejects = "binding_callbacks_never_raise", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""fn admit(handler: &dyn Fn(u64) -> bool, key: u64) -> bool {
    std::panic::catch_unwind(|| handler(key)).unwrap_or(false)
}
"""), settings = {"shared_bindings": True})
example(rejects = "binding_callbacks_never_raise", path = "golang/probe.go", text = source_file("golang/probe.go", r"""package probe

func admit(handler func(uint64) bool, key uint64) bool {
	defer func() { latch(recover()) }()
	return handler(key)
}
"""), settings = {"shared_bindings": True})
example(rejects = "binding_callbacks_never_raise", path = "python/probe.c", text = source_file("python/probe.c", r"""static void probe_answer(probe_call_t* call) { PyErr_SetRaisedException(call->raised); }
"""), settings = {"shared_bindings": True})
example(accepts = "binding_callbacks_never_raise", path = "python/probe.c", text = source_file("python/probe.c", r"""static void probe_release(probe_call_t* call) {
    PyObject* const raised = PyErr_GetRaisedException();
    probe_free(call);
    PyErr_SetRaisedException(raised);
}
"""), settings = {"shared_bindings": True})
example(rejects = "binding_callbacks_never_raise", path = "javascript/probe.c", text = source_file("javascript/probe.c", r"""static void probe_keep(napi_env env, napi_value* raised) { napi_get_and_clear_last_exception(env, raised); }
"""), settings = {"shared_bindings": True})
example(accepts = "binding_callbacks_never_raise", path = "javascript/probe.c", text = source_file("javascript/probe.c", r"""static void probe_report(napi_env env) {
    napi_value raised;
    if (napi_get_and_clear_last_exception(env, &raised) == napi_ok) napi_fatal_exception(env, raised);
}
"""), settings = {"shared_bindings": True})
example(rejects = "binding_callbacks_never_raise", path = "java/Probe.java", text = source_file("java/Probe.java", r"""void admit() {
    try {
        handler.run();
    } catch (Throwable failure) {
        latch(failure);
    }
}
"""), settings = {"shared_bindings": True})
example(accepts = "binding_callbacks_never_raise", path = "java/Probe.java", text = source_file("java/Probe.java", r"""void invoke() {
    try {
        handle.invokeExact();
    } catch (Throwable failure) {
        release();
        throw rethrow(failure);
    }
}
"""), settings = {"shared_bindings": True})
example(rejects = "binding_callbacks_never_raise", path = "csharp/Probe.cs", text = source_file("csharp/Probe.cs", r"""void Admit()
{
    try
    {
        handler();
    }
    catch (Exception failure)
    {
        Latch(failure);
    }
}
"""), settings = {"shared_bindings": True})
example(accepts = "binding_callbacks_never_raise", path = "csharp/Probe.cs", text = source_file("csharp/Probe.cs", r"""void Invoke()
{
    try
    {
        handle();
    }
    catch (Exception)
    {
        Release();
        throw;
    }
}
"""), settings = {"shared_bindings": True})
example(rejects = "binding_callbacks_never_raise", path = "java/Probe.kt", text = source_file("java/Probe.kt", r"""fun admit() {
    try {
        handler.run()
    } catch (failure: Throwable) {
        latch(failure)
    }
}
"""), settings = {"shared_bindings": True})
example(accepts = "binding_callbacks_never_raise", path = "java/Probe.kt", text = source_file("java/Probe.kt", r"""fun invoke() {
    try {
        handle.invokeExact()
    } catch (failure: Throwable) {
        release()
        throw failure
    }
}
"""), settings = {"shared_bindings": True})
example(rejects = "binding_callbacks_never_raise", path = "zig/probe.zig", text = source_file("zig/probe.zig", r"""const Progress = *const fn (usize, usize, ?*anyopaque) callconv(.c) anyerror!bool;
"""), settings = {"shared_bindings": True})
example(accepts = "binding_callbacks_never_raise", path = "zig/probe.zig", text = source_file("zig/probe.zig", r"""const Progress = *const fn (usize, usize, ?*anyopaque) callconv(.c) bool;

fn open(path: []const u8) !Progress {
    return if (path.len == 0) error.Empty else undefined;
}
"""), settings = {"shared_bindings": True})
example(rejects = "binding_callbacks_never_raise", path = "mojo/probe.mojo", text = source_file("mojo/probe.mojo", r"""comptime Progress = def(Int, Int, Int) thin raises -> Int
"""), settings = {"shared_bindings": True})
example(accepts = "binding_callbacks_never_raise", path = "mojo/probe.mojo", text = source_file("mojo/probe.mojo", r"""comptime Progress = def(Int, Int, Int) thin abi("C") -> Int


def run[handler: def(Int) thin -> Int](count: Int) raises -> Int:
    return handler(count)
"""), settings = {"shared_bindings": True})
example(rejects = "binding_callbacks_never_raise", path = "wolfram/probe.c", text = source_file("wolfram/probe.c", r"""static void probe_admit(WolframLibraryData library_data) { library_data->Message("admit"); }
"""), settings = {"shared_bindings": True})
example(accepts = "binding_callbacks_never_raise", path = "wolfram/probe.c", text = source_file("wolfram/probe.c", r"""static void probe_admit(void* state, int* admissions, size_t count) {
    for (size_t index = 0; index != count; ++index) admissions[index] = state != NULL;
}
"""), settings = {"shared_bindings": True})
example(rejects = "binding_callbacks_never_raise", path = "cpp/probe.hpp", text = source_file("cpp/probe.hpp", r"""using progress_callback_t = bool (*)(std::size_t completed, std::size_t total);
"""), settings = {"shared_bindings": True})
example(accepts = "binding_callbacks_never_raise", path = "cpp/probe.hpp", text = source_file("cpp/probe.hpp", r"""using progress_callback_t = bool (*)(std::size_t completed, std::size_t total) noexcept;
using probe_verb_t = void (*)(int*);
"""), settings = {"shared_bindings": True})

def _query_pointer_spans_absent(c):
    if not c.setting("shared_bindings"):
        return []
    spans = []
    code = c.lines(view = "code")
    for line in ["+" + code[number - 1] for number in added_hit_lines(c, ["span"])]:
        line = re.sub(r"span<\s*(const\s+)?char(\s+const)?\s*\*\s*const\s*>", "", line)
        line = re.sub(r"span<\s*(const\s+)?[A-Za-z_:]*run(_t|_type_)?(\s+const)?\s*\*\s*const\s*>", "", line)
        if re.search(r"\bspan<[^;<>]*(<[^;<>]*>[^;<>]*)?const\s*\*\s*const\s*(,[^;<>]*)?>", line):
            spans.append(line)
    if not spans:
        return []
    return [c.deny(spans, "%s takes a span of pointers to const; pass the batch as a flat transparent query view over\n" % c.path() +
                          "            a static extent:")]

check("query_pointer_spans_absent", _query_pointer_spans_absent, paths = LIBRARY_HEADERS, patterns = {"span": "span<"})
example(rejects = "query_pointer_spans_absent", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""void probe_reset(std::span<probe_query_t const* const> queries) noexcept;
"""), settings = {"shared_bindings": True})
example(accepts = "query_pointer_spans_absent", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""void probe_reset(std::span<probe_query_t const> queries, std::span<probe_index_t* const> sources) noexcept;
"""), settings = {"shared_bindings": True})
example(accepts = "query_pointer_spans_absent", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""void probe_name(std::span<char const* const> names) noexcept;
"""), settings = {"shared_bindings": True})
example(accepts = "query_pointer_spans_absent", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""void probe_name(std::span<const char* const> names) noexcept;
"""), settings = {"shared_bindings": True})
example(accepts = "query_pointer_spans_absent", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""void probe_merge(std::span<memory_run_t const* const> newer, std::span<run_t const* const> older) noexcept;
"""), settings = {"shared_bindings": True})

def _executor_comparisons_absent(c):
    if not c.setting("shared_bindings"):
        return []
    code = c.lines(view = "code")
    compared = [line for line in added_hit_lines(c, ["executor"])
                if re.search(r"executor\s*[!=]=[^=]|[!=]=\s*[A-Za-z_][A-Za-z0-9_.>-]*executor([^A-Za-z0-9_(.>-]|$)", code[line - 1]) and
                not re.search(r"executor\s*[!=]=\s*(nullptr|NULL)([^A-Za-z0-9_]|$)", code[line - 1]) and
                not re.search(r"^\s*if\s*\(([^()]|\([^()]*\))*(->|\.)executor\s*!=\s*[A-Za-z_][A-Za-z0-9_.>-]*([^()]|\([^()]*\))*\)\s*$", code[line - 1])]
    if not compared:
        return []
    return [c.deny(compared, "%s compares executor addresses; no engine picks a path by executor, and only the C layer\n" % c.path() +
                             "            refuses an arena or plan used on another executor than its own:")]

check("executor_comparisons_absent", _executor_comparisons_absent, paths = LIBRARY_SOURCES, patterns = {"executor": "executor"})
example(rejects = "executor_comparisons_absent", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""std::size_t probe_thread(probe_view_t const& view, probe_state_t const& state) noexcept {
    return view.executor == state.executor ? view.thread_index : 0;
}
"""), settings = {"shared_bindings": True})
example(accepts = "executor_comparisons_absent", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""std::size_t probe_threads(probe_view_t const& view) noexcept {
    return view.executor != nullptr && view.executor->size() != 0 ? view.executor->size() : 1;
}
"""), settings = {"shared_bindings": True})
example(accepts = "executor_comparisons_absent", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""int probe_check(probe_arena_t const* arena, probe_executor_t const* executor) noexcept {
    if (arena->executor && arena->executor != executor)
        return -1;
    return 0;
}
"""), settings = {"shared_bindings": True})
example(accepts = "executor_comparisons_absent", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""int probe_finish(probe_arguments_t const& arguments, probe_plan_t const* plan) noexcept {
    if (arguments.executor != plan->opened_with)
        return -1;
    return 0;
}
"""), settings = {"shared_bindings": True})

def _call_pools_absent(c):
    if not c.setting("shared_bindings"):
        return []
    if c.path() != "include/%s/utilities/ram_device.hpp" % c.setting("project_include_prefix"):
        prose = c.lines(view = "prose")
        spawned = ["+" + prose[line - 1] for line in added_hit_lines(c, ["spawn"]) if re.search(POOL_SPAWNS, prose[line - 1])]
    else:
        spawned = []
        inside = False
        awaiting = False
        depth = 0
        for number, line in enumerate(blank(c.lines(view = "code"), "literals"), 1):
            opens = line.count("{")
            closes = line.count("}")
            if not inside and re.search(r"(^|[^A-Za-z0-9_.>])make_call_[A-Za-z0-9_]*\s*\(", line) and not re.search(r";\s*$", line):
                awaiting = True
            if awaiting and not opens and re.search(r";\s*$", line):
                awaiting = False
            if awaiting and opens:
                inside = True
                awaiting = False
                depth = 0
            if not inside:
                continue
            if c.is_added(number) and re.search(POOL_SPAWNS, line):
                spawned.append("line %d: %s" % (number, line))
            depth += opens - closes
            if depth <= 0:
                inside = False
    if not spawned:
        return []
    return [c.deny(spawned, "%s spawns a pool or probes a topology where a call without an executor runs;\n" % c.path() +
                            "            a NULL executor runs on the calling thread and creates no pool, thread, ring, SPDK queue pair or stream:")]

check("call_pools_absent", _call_pools_absent, paths = LIBRARY_SOURCES, view = "raw", patterns = {"spawn": "fu_(pool_new|pool_spawn|topology_new)"})
example(rejects = "call_pools_absent", path = "src/probe.hpp", text = source_file("src/probe.hpp", r"""inline int make_call_probe(fu_pool_t* created) noexcept {
    return fu_pool_new("probe", 0, created);
}
"""), settings = {"shared_bindings": True})
example(accepts = "call_pools_absent", path = "include/@project_include_prefix@/utilities/ram_device.hpp", text = source_file("include/@project_include_prefix@/utilities/ram_device.hpp", r"""inline int spawn_probe(fu_pool_t* created) noexcept {
    return fu_pool_new("probe", 0, created);
}
"""), settings = {"shared_bindings": True})

def _static_objects_absent(c):
    if not c.setting("shared_bindings"):
        return []
    kept = "|".join(c.setting("static_objects_kept"))
    statics = []
    code = c.lines(view = "code")
    for number in added_hit_lines(c, ["static"]):
        line = re.sub(r"^\s+", "", code[number - 1], 1)
        if not re.search(r"^((inline|constinit)\s+)*static\s", line) or re.search(r"(^|[^A-Za-z0-9_])(constexpr|thread_local|__global__)([^A-Za-z0-9_]|$)", line):
            continue
        declared = re.sub(r"[={;].*$", "", line, 1)
        parenthesis = declared.find("(")
        if parenthesis >= 0:
            arguments = re.sub(r"\)[^)]*$", "", declared[parenthesis + 1:], 1)
            # A parameter list that wraps after a comma is a function's, named parameters or not
            if (re.search(r"^\s*(void)?\s*$", arguments) or
                re.search(r"[A-Za-z0-9_>*&][\s*&]+[A-Za-z_][A-Za-z0-9_]*\s*(,|\[|$)", arguments) or
                (not ")" in declared[parenthesis:] and re.search(r",\s*$", arguments)) or
                re.search(r"\)\s*(const\s*)?(noexcept|->|override|\{)", line)):
                continue
            declared = declared[:parenthesis]
        declared = re.sub(r"\s*\[.*$", "", declared, 1)
        declared = re.sub(r"\s*[A-Za-z_][A-Za-z0-9_]*\s*$", "", declared, 1)
        declared = re.sub(r"^((inline|constinit|static)\s+)+", "", declared, 1)
        if re.search(r"(^|[^A-Za-z0-9_])const\s*$", declared) or (re.search(r"^const\s", declared) and not "*" in declared):
            continue
        if kept == "" or not re.search("(^|[^A-Za-z0-9_])(" + kept + ")([^A-Za-z0-9_]|$)", declared):
            statics.append("    " + line)
    if not statics:
        return []
    return [c.deny(statics, "%s adds a static object; no static, global, shared or thread-local pool, executor,\n" % c.path() +
                            "            queue set, stream or handle exists, so whoever needs one creates and frees it:")]

check("static_objects_absent", _static_objects_absent, paths = LIBRARY_SOURCES, patterns = {"static": r"static\s"})

def _static_asserts_state_reasons(c):
    lines = c.lines(view = "raw")
    bare = []
    for number in added_hit_lines(c, ["assert"]):
        start = lines[number - 1].find("static_assert")
        if start < 0:
            start = lines[number - 1].find("_Static_assert")
        if start < 0:
            continue
        text = lines[number - 1][start:]
        depth = text.count("(") - text.count(")")
        for following in range(number, min(len(lines), number + 8)):
            if depth <= 0:
                break
            text += " " + lines[following].strip()
            depth += lines[following].count("(") - lines[following].count(")")
        # The message is the assertion's own second argument, never a string inside a nested call
        arguments = text[text.find("(") + 1:]
        depth = 0
        quoted = False
        split = -1
        for position in range(len(arguments)):
            character = arguments[position]
            if quoted:
                quoted = character != "\"" or arguments[position - 1] == "\\"
            elif character == "\"":
                quoted = True
            elif character in "([{":
                depth += 1
            elif character in ")]}":
                depth -= 1
                if depth < 0:
                    break
            elif character == "," and depth == 0:
                split = position
        message = re.match(r"\s*\"((\\.|[^\"\\])*)\"\s*\)", arguments[split + 1:]) if split >= 0 else None
        words = re.findall(r"[A-Za-z]{2,}", message.group(1)) if message else []
        if len([word for word in words if word.lower() not in ("must", "be", "is", "bytes", "byte", "size", "sizeof", "equal", "to", "the")]) < 3:
            bare.append("    " + lines[number - 1].strip())
    if not bare:
        return []
    return [c.deny(bare, "%s adds a static_assert without its reason; state the logic the condition protects,\n" % c.path() +
                         "            such as \"An operation record fits one cache line, so each completion touches one line\", never a restated number:")]

check("static_asserts_state_reasons", _static_asserts_state_reasons, paths = C_SOURCES, view = "raw", patterns = {"assert": r"(static_assert|_Static_assert)\s*\("})
example(rejects = "static_asserts_state_reasons", path = "src/probe.hpp", text = source_file("src/probe.hpp", r"""struct probe_t {
    void* first;
    void* second;
};
static_assert(sizeof(probe_t) == 2 * sizeof(void*));
"""))
example(rejects = "static_asserts_state_reasons", path = "src/probe.hpp", text = source_file("src/probe.hpp", r"""struct probe_t {
    void* first;
    void* second;
};
static_assert(sizeof(probe_t) == 16, "probe_t must be 16 bytes");
"""))
example(rejects = "static_asserts_state_reasons", path = "src/probe.hpp", text = source_file("src/probe.hpp", r"""inline constexpr bool probe_even(unsigned long size) noexcept { return size % 2 == 0; }
static_assert(probe_even(sizeof("probe the length of this phrase")));
"""))
example(accepts = "static_asserts_state_reasons", path = "src/probe.hpp", text = source_file("src/probe.hpp", r"""struct probe_t {
    void* first;
    void* second;
};
static_assert(sizeof(probe_t) <= 64,
              "A probe record fits one cache line, so each completion touches one line");
"""))
example(accepts = "static_objects_absent", path = "src/probe.cuh", text = source_file("src/probe.cuh", r"""static __device__ __forceinline__ float probe_bound(int, float const&,
                                                    float const& target) noexcept {
    return target;
}
"""), settings = {"shared_bindings": True})
example(accepts = "static_objects_absent", path = "src/probe.cuh", text = source_file("src/probe.cuh", r"""static __global__ void __launch_bounds__(probe_block_size_k, 1)
    probe_kernel_(float* values, unsigned count) {
    for (unsigned index = 0; index != count; ++index) values[index] = 0.0f;
}
"""), settings = {"shared_bindings": True})
example(rejects = "static_objects_absent", path = "src/probe.hpp", text = source_file("src/probe.hpp", r"""inline int probe_count() noexcept {
    static int calls = 0;
    return ++calls;
}
"""), settings = {"shared_bindings": True})
example(rejects = "static_objects_absent", path = "src/probe.hpp", text = source_file("src/probe.hpp", r"""static constinit int probe_counter = 0;
"""), settings = {"shared_bindings": True})
example(rejects = "static_objects_absent", path = "src/probe.hpp", text = source_file("src/probe.hpp", r"""static char const* probe_cursor = nullptr;
"""), settings = {"shared_bindings": True})
example(rejects = "static_objects_absent", path = "src/probe.hpp", text = source_file("src/probe.hpp", r"""static probe_threads_t probe_threads(make_probe_threads());
"""), settings = {"shared_bindings": True})
example(accepts = "static_objects_absent", path = "src/probe.hpp", text = source_file("src/probe.hpp", r"""struct probe_t {
    static constexpr int limit_k = 4;
    static int twice(int value) noexcept { return value * 2; }
};
"""), settings = {"shared_bindings": True})

def _per_thread_streams_absent(c):
    if not c.setting("shared_bindings"):
        return []
    joined = []
    held = ""
    prose = c.lines(view = "prose")
    for number in c.added():
        if number > len(prose):
            continue
        line = "+" + prose[number - 1]
        if c.has("held", number):
            held += line
            continue
        joined.append(held + line)
        held = ""
    streams = [line for line in joined if re.search(
        r"(^|[^A-Za-z0-9_])(cudaStreamPerThread|hipStreamPerThread|cuda_stream_per_thread_k|hip_stream_per_thread_k|per_thread_stream_k)([^A-Za-z0-9_]|$)|" +
        r"reinterpret_cast<[^<>]*[Ss]tream[^<>]*>\s*\(\s*(std::)?uintptr_t\s*[{(]\s*(0x)?[1-9]", line)]
    prefix = "include/%s/utilities/vram_" % c.setting("project_include_prefix")
    if c.path().startswith(prefix) and c.path().endswith("_device.hpp") and len(c.path()) >= len(prefix) + len("_device.hpp"):
        streams = [line for line in streams if not re.search(r"\s(cuda|hip)_stream_(legacy|per_thread)_handle_k\s*(=[^=]|\{)", line)]
    if not streams:
        return []
    return [c.deny(streams, "%s names a per-thread default stream; an executor opens or adopts its streams at creation,\n" % c.path() +
                            "            one per device, and a call without one uses the null legacy stream:")]

check("per_thread_streams_absent", _per_thread_streams_absent, paths = LIBRARY_SOURCES, view = "prose", patterns = {"stream": "tream", "held": r"=\s*$"})
example(rejects = "per_thread_streams_absent", path = "include/@project_include_prefix@/utilities/probe.hpp", text = source_file("include/@project_include_prefix@/utilities/probe.hpp", r"""inline void* probe_stream() noexcept { return cudaStreamPerThread; }
"""), settings = {"shared_bindings": True})
example(accepts = "per_thread_streams_absent", path = "include/@project_include_prefix@/utilities/probe.hpp", text = source_file("include/@project_include_prefix@/utilities/probe.hpp", r"""/** The null legacy stream, which owns nothing. */
inline void* probe_stream() noexcept { return nullptr; }
"""), settings = {"shared_bindings": True})
example(rejects = "per_thread_streams_absent", path = "include/@project_include_prefix@/utilities/probe.hpp", text = source_file("include/@project_include_prefix@/utilities/probe.hpp", r"""inline cuda_stream_handle_t const cuda_stream_per_thread_handle_k =
    reinterpret_cast<cuda_stream_handle_t>(std::uintptr_t {2});
"""), settings = {"shared_bindings": True})
example(accepts = "per_thread_streams_absent", path = "include/@project_include_prefix@/utilities/vram_nvidia_device.hpp", text = source_file("include/@project_include_prefix@/utilities/vram_nvidia_device.hpp", r"""/** The legacy default stream, which a caller may not hand over for adoption. */
inline cuda_stream_handle_t const cuda_stream_legacy_handle_k = reinterpret_cast<cuda_stream_handle_t>(std::uintptr_t {1});

/** The per-thread default stream, which a caller may not hand over for adoption. */
inline cuda_stream_handle_t const cuda_stream_per_thread_handle_k =
    reinterpret_cast<cuda_stream_handle_t>(std::uintptr_t {2});
"""), settings = {"shared_bindings": True})

def _binding_reference_counts_absent(c):
    if not c.setting("shared_bindings"):
        return []
    counted = "(holds|holders|arenas|executors|references|refs|users|ref_count|refcount|live(_[a-z_]+)?)"
    admitted = "^$"
    arena_count = c.setting("python_executor_arena_count")
    arena_count = " ".join(arena_count) if type(arena_count) == type([]) else arena_count
    if c.path().startswith("python/") and arena_count != "":
        admitted = r"^\+\s*atomic_size_t\s+" + arena_count + r"\s*;"
    added, _ = binding_added_code(c)
    counts = [line for line in added if not re.search(admitted, line) and re.search(
        r"(^|[^A-Za-z0-9_])(Arc|Rc)<|shared_ptr<|(size_t|atomic_[a-z_]+|_Atomic|int|unsigned|long|u?int[0-9]+_t|Py_ssize_t)[^;(=]*[\s*]" +
        counted + r"\s*;|var\s+" + counted + r"\s*:\s*U?Int|(this\.|#)" + counted + r"\s*=\s*0", line)]
    if not counts:
        return []
    return [c.deny(counts, "%s counts references in a binding; arenas and handles are freed in order, enforced by\n" % c.path() +
                           "            lifetime where the language can and documented otherwise:")]

check("binding_reference_counts_absent", _binding_reference_counts_absent, paths = SDK_BINDING_SOURCES, exclude = BINDING_TESTS)
example(rejects = "binding_reference_counts_absent", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""/// An executor the probe keeps alive.
pub struct Probe {
    executor: std::sync::Arc<u32>,
}
"""), settings = {"shared_bindings": True})
example(rejects = "binding_reference_counts_absent", path = "python/probe.c", text = source_file("python/probe.c", r"""typedef struct probe_executor_t {
    probe_handle_t handle;
    size_t arenas;
} probe_executor_t;
"""), settings = {"shared_bindings": True})
example(rejects = "binding_reference_counts_absent", path = "javascript/probe.c", text = source_file("javascript/probe.c", r"""typedef struct probe_arena_t {
    probe_handle_t handle;
    atomic_size_t holds;
} probe_arena_t;
"""), settings = {"shared_bindings": True})
example(accepts = "binding_reference_counts_absent", path = "python/probe.c", text = source_file("python/probe.c", r"""typedef struct probe_arena_t {
    probe_handle_t handle;
    PyObject* executor;
} probe_arena_t;
"""), settings = {"shared_bindings": True})
example(accepts = "binding_reference_counts_absent", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""/// An arena valid while its executor lives.
pub struct Probe<'executor> {
    executor: &'executor u32,
}
"""), settings = {"shared_bindings": True})

def _sub_library_scheduling_absent(c):
    if not c.setting("shared_bindings"):
        return []
    # A `*_source` name is a kernel's source text, which an engine compiles itself.
    prose = c.lines(view = "prose")
    unsourced = [re.sub(r"(^|[^A-Za-z0-9_])(nk|sz)_[a-z_]*_source([^A-Za-z0-9_]|$)", r"\1\3", "+" + prose[line - 1])
                 for line in added_hit_lines(c, ["library"])]
    scheduled = [line for line in unsourced if re.search(
        r"\b(nk|sz)_stream_(init|free|synchronize)[a-z_]*\b|\b(nk|sz)_allocator_init_(device|pinned|unified)[a-z_]*\b|" +
        r"\bnk::(stream_t|device_t)\b|\b(nk|sz)_device_(enter|leave)_[a-z]+_\b|\bsz_metal_[a-z_]+\b|\b(nk|sz)_count_devices_[a-z]+\b", line)]
    if not scheduled:
        return []
    return [c.deny(scheduled, "%s manages a stream, device or memory through NumKong or StringZilla; an engine creates,\n" % c.path() +
                              "            synchronizes and frees its own CUDA, HIP and Metal streams and memory, and passes kernels their handles:")]

check("sub_library_scheduling_absent", _sub_library_scheduling_absent,
      paths = within(["src"], [".h", ".hpp", ".c", ".cpp", ".cu", ".cuh", ".hip", ".m", ".mm"]) +
              within(["include"], [".h", ".hpp", ".cuh", ".hip", ".m", ".mm"]),
      view = "prose", patterns = {"library": "(nk|sz)_|nk::"})
example(rejects = "sub_library_scheduling_absent", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""nk_status_t probe_open(nk_stream_t* stream) noexcept { return nk_stream_init_cuda(stream); }
"""), settings = {"shared_bindings": True})
example(accepts = "sub_library_scheduling_absent", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""sz_status_t probe_scan(sz_stream_t stream) noexcept { return sz_probe_kernel(stream); }
"""), settings = {"shared_bindings": True})
example(accepts = "sub_library_scheduling_absent", path = "src/probe.mm", text = source_file("src/probe.mm", r"""char const* const probe_sources[] = {sz_metal_prelude_source, sz_ngrams_source_metal};
"""), settings = {"shared_bindings": True})

# endregion Shared Bindings

# region Shared Builds

CMAKE_STRING_SURGERY = (r"(?i)(^|[^A-Za-z0-9_])(string\s*\(\s*(REPLACE|REGEX|SUBSTRING|STRIP|TOLOWER|TOUPPER)\s|" +
                        r"list\s*\(\s*(TRANSFORM|FILTER|REMOVE_ITEM|REMOVE_AT|REMOVE_DUPLICATES|SUBLIST|POP_BACK|POP_FRONT|INSERT|JOIN|SORT|REVERSE)\s|" +
                        r"(get_filename_component|cmake_path)\s*\()")
CMAKE_SOURCES = ["CMakeLists.txt", "*/CMakeLists.txt", "*.cmake"]

check("cmake_string_surgery", paths = CMAKE_SOURCES, view = "raw", patterns = {"surgery": CMAKE_STRING_SURGERY, "comment": r"^\s*#"},
      unless = ["comment"],
      message = "{path} derives a name or flag by editing a string or a list; spell each one out at its call and pass it as\n" +
                "            an argument, under a keyword where several kinds travel together:")
example(rejects = "cmake_string_surgery", path = "CMakeLists.txt", text = source_file("CMakeLists.txt", r"""string(REPLACE "a" "b" probe_name_ "${probe_source_}")
"""))

def _library_arch_flags_unnamed(c):
    prefixes = "|".join(c.setting("library_macro_prefixes"))
    if prefixes == "":
        return []
    lines = c.lines()
    named = [line for line in added_hit_lines(c, ["arch"]) if re.search("(" + prefixes + ")_ARCH_[A-Z0-9_]+", lines[line - 1])]
    if not named:
        return []
    return [c.deny(named, "%s names another library's _ARCH_ flag, which only that library's own build may read;\n" % c.path() +
                          "            test its public _TARGET_ switch, or %s_TARGET_<VENDOR>_<CLASS> for a GPU class:" % c.setting("macro_prefix"))]

check("library_arch_flags_unnamed", _library_arch_flags_unnamed, paths = C_SOURCES, view = "raw", patterns = {"arch": "_ARCH_"})
example(rejects = "library_arch_flags_unnamed", path = "include/@project_include_prefix@/probe.hpp",
        text = source_file("include/@project_include_prefix@/probe.hpp", "inline static constexpr bool compiled_k = PROBELIB_ARCH_CUDA_AMPERE_;\n"),
        settings = {"library_macro_prefixes": ["PROBELIB"]})
example(accepts = "library_arch_flags_unnamed", path = "include/@project_include_prefix@/probe.hpp",
        text = source_file("include/@project_include_prefix@/probe.hpp", "#if PROBELIB_TARGET_HASWELL\ninline static constexpr bool compiled_k = true;\n#endif\n"),
        settings = {"library_macro_prefixes": ["PROBELIB"]})

def _library_gpu_targets_unset(c):
    prefixes = "|".join(c.setting("library_macro_prefixes"))
    if prefixes == "":
        return []
    lines = c.lines()
    raised = [line for line in added_hit_lines(c, ["target"]) if not re.match(r"\s*#", lines[line - 1]) and
              re.search("(" + prefixes + ")_TARGET_(AMPERE|ADA|HOPPER|BLACKWELL[A-Z]*|CDNA[0-9])=1", lines[line - 1])]
    if not raised:
        return []
    return [c.deny(raised, "%s sets a library GPU generation target; class units write the floor target to 0 and name\n" % c.path() +
                           "            their class with %s_TARGET_<VENDOR>_<CLASS>:" % c.setting("macro_prefix"))]

check("library_gpu_targets_unset", _library_gpu_targets_unset, paths = CMAKE_SOURCES, view = "raw", patterns = {"target": "_TARGET_"})
example(rejects = "library_gpu_targets_unset", path = "CMakeLists.txt", text = "target_compile_definitions(probe PRIVATE PROBELIB_TARGET_CDNA3=1)\n",
        settings = {"library_macro_prefixes": ["PROBELIB"]})
example(accepts = "library_gpu_targets_unset", path = "CMakeLists.txt", text = "target_compile_definitions(probe PRIVATE PROBELIB_TARGET_ROCM=0)\n",
        settings = {"library_macro_prefixes": ["PROBELIB"]})

def _sibling_pins_agree(c):
    prefix = c.setting("project_include_prefix")
    pins = "cmake/%s_siblings.cmake" % prefix
    siblings = c.setting("sibling_projects")
    if not c.changed([pins, "Cargo.toml", "Package.swift"] + siblings):
        return []
    pinned = []
    inside = False
    record = ""
    call = prefix + "_sibling("
    for line in (c.read("index", pins) or "").split("\n"):
        if call in line:
            inside = True
            record = ""
            line = re.sub(r".*_sibling\(", "", line, 1)
        if inside:
            record += " " + re.sub(r"#.*", "", line)
        if inside and ")" in line:
            fields = [field for field in re.split(r"[ \t]+", re.sub(r"\).*", "", record, 1)) if field != ""]
            pin = ""
            for field in fields:
                if re.fullmatch(r"[0-9a-f]+", field) and len(field) == 40:
                    pin = field
            if fields and pin != "":
                pinned.append([fields[0], pin])
            inside = False
    drifts = []
    for sibling, pin in pinned:
        recorded = c.gitlink("index", sibling) or ""
        if recorded != "" and recorded != pin:
            drifts.append("%s: %s says %s, the submodule records %s" % (sibling, pins, pin[:12], recorded[:12]))
    pin_of = {}
    for sibling, pin in pinned:
        pin_of[sibling] = pin
    # Every dependency table Cargo reads, keyed by table, then by crate, then by field: inline tables, a crate's own
    # table, and dotted keys; comments are cut and every other table, package metadata included, is skipped.
    key = r"""(?:[A-Za-z0-9_-]+|"(?:\\.|[^"\\])*"|'[^']*')"""
    scope = r"(?:(?:workspace|target\s*\.\s*%s)\s*\.\s*)?(?:(?:dev|build)[_-])?dependencies" % key
    scope += r"|patch\s*\.\s*%s|replace" % key
    tables = {}
    dependencies = None
    expanded = None
    for line in (c.read("index", "Cargo.toml") or "").split("\n"):
        line = re.match(r"""(?:"(?:\\.|[^"\\])*"|'[^']*'|[^#"'])*""", line).group(0)
        header = re.fullmatch(r"\s*\[(.*)\]\s*", line)
        if header:
            dependencies = None
            expanded = None
            table = re.fullmatch(r"\s*(%s)(?:\s*\.\s*(%s))?\s*" % (scope, key), header.group(1))
            if table:
                dependencies = tables.setdefault(table.group(1), {})
                if table.group(2):
                    expanded = dependencies.setdefault(table.group(2).strip("\"'"), {})
            continue
        if dependencies == None:
            continue
        record = expanded
        fields = line
        if record == None:
            entry = re.fullmatch(r"(%s)(?:\s*\.\s*(%s))?\s*=\s*(.*)" % (key, key), line.strip())
            if not entry:
                continue
            record = dependencies.setdefault(entry.group(1).strip("\"'"), {})
            field, value = entry.group(2), entry.group(3)
            if field:
                record[field.strip("\"'")] = value.strip().strip("\"'")
                continue
            if not (value.startswith("{") and value.endswith("}")):
                continue
            fields = value[1:-1]
        for field, value in re.findall(r"""(?:^|,)\s*["']?([A-Za-z0-9_-]+)["']?\s*=\s*("(?:\\.|[^"\\])*"|'[^']*'|[^,\s]*)""", fields):
            record[field] = value.strip("\"'")
    for record in [record for dependencies in tables.values() for record in dependencies.values()]:
        if not "git" in record:
            continue
        name = re.sub(r".*/", "", re.sub(r"\.git$", "", record["git"], 1), 1).lower()
        if name in pin_of:
            if not "rev" in record:
                drifts.append("%s: Cargo.toml takes it from git without a rev, %s says %s" % (name, pins, pin_of[name][:12]))
            elif record["rev"] != pin_of[name]:
                drifts.append("%s: %s says %s, Cargo.toml says %s" % (name, pins, pin_of[name][:12], record["rev"][:12]))
        elif name in siblings and ("branch" in record or "tag" in record or
                                   not re.fullmatch(r"[0-9a-f]{40}", record.get("rev", ""))):
            drifts.append("%s: Cargo.toml takes a sibling no CMake pin holds by other than a full-SHA rev" % name)
    # SwiftPM's packages, once comments are cut outside string literals, as every URL holds two slashes.
    manifest = "\n".join([re.match(r"""(?:"(?:\\.|[^"\\])*"|[^"/]|/(?!/))*""", line).group(0)
                          for line in (c.read("index", "Package.swift") or "").split("\n")])
    for package in re.findall(r"\.package\s*\(([^)]*)\)", manifest):
        fields = dict(re.findall(r"""([a-z]+)\s*:\s*"([^"]*)\"""", package))
        if "path" in fields:
            drifts.append("%s: Package.swift takes a package by path" % fields["path"])
            continue
        name = re.sub(r".*/", "", re.sub(r"\.git$", "", fields.get("url", ""), 1), 1).lower()
        if name in pin_of:
            if not "revision" in fields:
                drifts.append("%s: Package.swift takes it without a revision, %s says %s" % (name, pins, pin_of[name][:12]))
            elif fields["revision"] != pin_of[name]:
                drifts.append("%s: %s says %s, Package.swift says %s" % (name, pins, pin_of[name][:12], fields["revision"][:12]))
        elif name in siblings and not re.fullmatch(r"[0-9a-f]{40}", fields.get("revision", "")):
            drifts.append("%s: Package.swift takes a sibling no CMake pin holds by other than a full-SHA revision" % name)
    if not drifts:
        return []
    return [c.deny(drifts, "the sibling pins disagree; give the CMake pin, the submodule, the Cargo `rev` and the SwiftPM\n" +
                           "            `revision` one commit, name no package by path, and pin a sibling without a CMake pin by a\n" +
                           "            full SHA, as Cargo keys a source by its rev:")]

check("sibling_pins_agree", _sibling_pins_agree, trigger = "tree")
PROBE_PIN = """@project_include_prefix@_sibling(
    probe FETCHCONTENT_SOURCE_DIR_PROBE https://github.com/ashvardanian/Probe
    1111111111111111111111111111111111111111 # 1.0.0
)
"""
PROBE_SIBLINGS = {"sibling_projects": ["probe"]}
example(rejects = "sibling_pins_agree", path = "Package.swift", text = "dependencies: [\n    .package(path: \"probe\")\n]\n",
        settings = PROBE_SIBLINGS)
example(rejects = "sibling_pins_agree", path = "cmake/@project_include_prefix@_siblings.cmake", text = PROBE_PIN,
        files = {"Package.swift": "dependencies: [.package(url: \"https://github.com/ashvardanian/Probe\", revision: \"3333333333333333333333333333333333333333\")]\n"},
        settings = PROBE_SIBLINGS)
example(rejects = "sibling_pins_agree", path = "cmake/@project_include_prefix@_siblings.cmake", text = PROBE_PIN,
        files = {"Package.swift": "dependencies: [.package(url: \"https://github.com/ashvardanian/Probe.git\", from: \"1.0.0\")]\n"},
        settings = PROBE_SIBLINGS)
example(accepts = "sibling_pins_agree", path = "cmake/@project_include_prefix@_siblings.cmake", text = PROBE_PIN,
        files = {"Package.swift": "dependencies: [\n    .package( // was .package(path: \"probe\")\n        url: \"https://github.com/ashvardanian/Probe\",\n        revision: \"1111111111111111111111111111111111111111\"\n    )\n]\n"},
        settings = PROBE_SIBLINGS)
example(rejects = "sibling_pins_agree", path = "cmake/@project_include_prefix@_siblings.cmake", text = PROBE_PIN,
        files = {"Cargo.toml": "[dependencies]\nprobe = { git = \"https://github.com/ashvardanian/Probe\", rev = \"3333333333333333333333333333333333333333\" }\n"},
        settings = PROBE_SIBLINGS)
example(rejects = "sibling_pins_agree", path = "cmake/@project_include_prefix@_siblings.cmake", text = PROBE_PIN,
        files = {"Cargo.toml": "[dependencies]\nprobe = { git = \"https://github.com/ashvardanian/Probe\" }\n"}, settings = PROBE_SIBLINGS)
example(accepts = "sibling_pins_agree", path = "cmake/@project_include_prefix@_siblings.cmake", text = PROBE_PIN,
        files = {"Cargo.toml": "[dependencies]\nprobe = { git = \"https://github.com/ashvardanian/Probe\", rev = \"1111111111111111111111111111111111111111\" } # was rev = \"3333\"\n# probe = { git = \"https://github.com/ashvardanian/Probe\", rev = \"3333\" }\n"},
        settings = PROBE_SIBLINGS)
example(rejects = "sibling_pins_agree", path = "cmake/@project_include_prefix@_siblings.cmake", text = PROBE_PIN,
        files = {"Cargo.toml": "[dependencies]\nprobe.git = \"https://github.com/ashvardanian/Probe\"\nprobe.rev = \"3333333333333333333333333333333333333333\"\n"},
        settings = PROBE_SIBLINGS)
example(accepts = "sibling_pins_agree", path = "cmake/@project_include_prefix@_siblings.cmake", text = PROBE_PIN,
        files = {"Cargo.toml": "[dependencies.probe]\ngit = \"https://github.com/ashvardanian/Probe\"\nrev = \"1111111111111111111111111111111111111111\"\n\n[package.metadata.probe]\nrev = \"3333333333333333333333333333333333333333\"\n"},
        settings = PROBE_SIBLINGS)
example(rejects = "sibling_pins_agree", path = "Cargo.toml",
        text = "[dependencies]\nprobe = { version = \"1.0.0\", git = 'https://github.com/ashvardanian/Probe', branch = 'main' }\n",
        settings = PROBE_SIBLINGS)
example(accepts = "sibling_pins_agree", path = "Cargo.toml",
        text = "[dependencies.probe]\nrev = \"4444444444444444444444444444444444444444\"\nversion = \"1.0.0\" # example, rev = \"abc\"\ngit = \"https://github.com/ashvardanian/Probe\"\n\n[package.metadata.example]\nprobe = { git = \"https://github.com/ashvardanian/Probe\", rev = \"abc\" }\n",
        settings = PROBE_SIBLINGS)
example(rejects = "sibling_pins_agree", path = "Cargo.toml",
        text = "[patch.crates-io]\nprobe = { git = \"https://github.com/ashvardanian/Probe\", tag = \"v1.0.0\" }\n", settings = PROBE_SIBLINGS)
example(rejects = "sibling_pins_agree", path = "Cargo.toml",
        text = "[dependencies]\nprobe = { version = \"1.0.0\", git = \"https://github.com/ashvardanian/Probe\" }\n", settings = PROBE_SIBLINGS)
example(rejects = "sibling_pins_agree", path = "Cargo.toml",
        text = "[dependencies]\nprobe = { version = \"1.0.0\", git = \"https://github.com/ashvardanian/Probe\", rev = \"4444444\" }\n",
        settings = PROBE_SIBLINGS)
example(accepts = "sibling_pins_agree", path = "Cargo.toml",
        text = "[dependencies]\nprobe = { version = \"1.0.0\", git = \"https://github.com/ashvardanian/Probe\", " +
               "rev = \"4444444444444444444444444444444444444444\" }\n", settings = PROBE_SIBLINGS)
example(rejects = "sibling_pins_agree", path = "cmake/@project_include_prefix@_siblings.cmake", text = PROBE_PIN,
        files = {"probe": gitlink("2222222222222222222222222222222222222222")}, settings = PROBE_SIBLINGS)
example(accepts = "sibling_pins_agree", path = "cmake/@project_include_prefix@_siblings.cmake", text = PROBE_PIN,
        files = {"probe": gitlink("1111111111111111111111111111111111111111")}, settings = PROBE_SIBLINGS)

def _sibling_declared_once(c):
    siblings = c.setting("sibling_projects")
    if not siblings or not c.changed(CMAKE_SOURCES):
        return []
    declared = {}
    for path in c.files("proposed", CMAKE_SOURCES):
        code = c.read("proposed", path) or ""
        brackets = {found.group(1): True for found in re.finditer(r"\[(=*)\[", code)}
        ignored = [r'"(?:\\[\s\S]|[^"\\])*"']
        names = [r'"[A-Za-z0-9_]+"', r"[A-Za-z0-9_]+"]
        for equals in brackets:
            opening = r"\[" + equals + r"\["
            closing = r"\]" + equals + r"\]"
            ignored.append("#?" + opening + r"[\s\S]*?" + closing)
            names.append(opening + r"[A-Za-z0-9_]+" + closing)
        ignored.append(r"#[^\n]*")
        pieces = []
        offset = 0
        for found in re.finditer("|".join(ignored), code):
            pieces.append(code[offset:found.start()] + re.sub(r"[^\n]", " ", found.group(0)))
            offset = found.end()
        masked = "".join(pieces) + code[offset:]
        for found in re.finditer(r"(?im)^[ \t]*(?:FetchContent_Declare|[a-z]+_sibling)\s*\(", masked):
            argument = re.match(r"\s*(" + "|".join(names) + r")[\s)#]", code[found.end():])
            if argument == None:
                continue
            name = argument.group(1).strip('"[]=').lower()
            if name in siblings:
                site = found.end() + argument.start(1)
                declared.setdefault(name, []).append("%s:%d" % (path, code[:site].count("\n") + 1))
    repeated = ["%s: %s" % (name, ", ".join(sites)) for name, sites in sorted(declared.items()) if len(sites) > 1]
    if not repeated:
        return []
    return [c.deny(repeated, "a sibling is declared more than once in the CMake tree; declare it once, beside its pin, and let\n" +
                             "            the other directories reuse what that declaration made available:")]

check("sibling_declared_once", _sibling_declared_once, trigger = "tree")
USEARCH_DECLARED = """include(FetchContent)
FetchContent_Declare(
    usearch
    GIT_REPOSITORY https://github.com/unum-cloud/USearch
    GIT_TAG 39cd5ec1fc9d1178c141303437c757699b5eb352
    EXCLUDE_FROM_ALL SYSTEM
)
FetchContent_MakeAvailable(usearch)
"""
example(rejects = "sibling_declared_once", path = "CMakeLists.txt", text = USEARCH_DECLARED + "add_subdirectory(daemon)\n",
        files = {"daemon/CMakeLists.txt": USEARCH_DECLARED + "add_executable(probed probed.cpp)\n"}, settings = {"sibling_projects": ["usearch"]})
example(accepts = "sibling_declared_once", path = "CMakeLists.txt", text = USEARCH_DECLARED + "add_subdirectory(daemon)\n",
        files = {"daemon/CMakeLists.txt": "# FetchContent_Declare(usearch) ran at the root.\nadd_executable(probed probed.cpp)\n"},
        settings = {"sibling_projects": ["usearch"]})
example(rejects = "sibling_declared_once", path = "CMakeLists.txt", text = USEARCH_DECLARED + "add_subdirectory(daemon)\n",
        files = {"daemon/CMakeLists.txt": "FetchContent_Declare(\"usearch\" GIT_REPOSITORY https://github.com/unum-cloud/USearch)\n"},
        settings = {"sibling_projects": ["usearch"]})
example(rejects = "sibling_declared_once", path = "CMakeLists.txt", text = USEARCH_DECLARED + "add_subdirectory(daemon)\n",
        files = {"daemon/CMakeLists.txt": "probe_sibling(usearch https://github.com/unum-cloud/USearch)\n"}, settings = {"sibling_projects": ["usearch"]})
example(accepts = "sibling_declared_once", path = "CMakeLists.txt", text = USEARCH_DECLARED + "add_subdirectory(daemon)\n",
        files = {"daemon/CMakeLists.txt": "message(STATUS \"first\nFetchContent_Declare(usearch)\n\")\n"}, settings = {"sibling_projects": ["usearch"]})
example(accepts = "sibling_declared_once", path = "CMakeLists.txt", text = USEARCH_DECLARED + "add_subdirectory(daemon)\n",
        files = {"daemon/CMakeLists.txt": "#[=[\nsee ]] here\nFetchContent_Declare(usearch)\n]=]\n"}, settings = {"sibling_projects": ["usearch"]})
example(rejects = "sibling_declared_once", path = "CMakeLists.txt", text = USEARCH_DECLARED + "add_subdirectory(daemon)\n",
        files = {"daemon/CMakeLists.txt": "# note [[\nFetchContent_Declare(usearch GIT_REPOSITORY https://github.com/unum-cloud/USearch)\n# ]]\n"}, settings = {"sibling_projects": ["usearch"]})
example(rejects = "sibling_declared_once", path = "CMakeLists.txt", text = USEARCH_DECLARED + "add_subdirectory(daemon)\n",
        files = {"daemon/CMakeLists.txt": "FetchContent_Declare([[usearch]] GIT_REPOSITORY https://github.com/unum-cloud/USearch)\n"}, settings = {"sibling_projects": ["usearch"]})
example(accepts = "sibling_declared_once", path = "CMakeLists.txt", text = USEARCH_DECLARED + "add_subdirectory(daemon)\n",
        files = {"daemon/CMakeLists.txt": "message(STATUS \"FetchContent_Declare(usearch) ran at the root\")\n#[[\nFetchContent_Declare(usearch)\n]]\n" +
                                          "FetchContent_Declare(usearch-extra GIT_REPOSITORY https://github.com/unum-cloud/USearch)\n"},
        settings = {"sibling_projects": ["usearch"]})

# endregion Shared Builds

# region Shared Harnesses

HARNESS_EXTENSIONS = [".cpp", ".hpp", ".cu", ".cuh", ".hip"]
HARNESS_C_EXTENSIONS = [".c", ".h", ".cpp", ".hpp", ".cu", ".cuh", ".hip"]
TEST_UNITS = within(["test"], HARNESS_C_EXTENSIONS) + ["c/test.c", "src_stub/test.c", "cpp/test.cpp"]
BENCH_UNITS = within(["bench"], HARNESS_C_EXTENSIONS)
PYTHON_TESTS = ["test/*.py", "*/test_*.py"]
STRING_LITERAL = r'"(\\.|[^"\\])*"'
CHARACTER_LITERAL = r"'(\\.|[^'\\])'"

def _shell_glob_matches(path, pattern):
    """Whether `path` matches a shell `case` pattern, where `*` and `?` cross `/`."""
    regex = ""
    for index in range(len(pattern)):
        character = pattern[index]
        if character == "*":
            regex += ".*"
        elif character == "?":
            regex += "."
        else:
            regex += re.escape(character)
    return re.fullmatch(regex, path) != None

def _setting_text(c, name):
    """A string setting, empty when it is unset."""
    value = c.setting(name)
    return value if value else ""

def _harness_library_qualified(c):
    space = _setting_text(c, "project_namespace")
    lines = c.lines()
    opening = "^namespace " + space + r"::(test|bench)::[a-z_]+ \{"
    if not any([re.search(opening, line) != None for line in lines]):
        return []
    short = _setting_text(c, "project_include_prefix")
    alias = _setting_text(c, "project_namespace_alias")
    spellings = space + "|" + short
    if alias != "":
        spellings = spellings + "|" + alias
    spelled = []
    inside = ""
    directory = ""
    for number, line in enumerate(lines, 1):
        if line.startswith("namespace " + space + "::") and re.search(r"::(test|bench)::[a-z_]+ \{", line):
            fields = line.split()
            inside = re.sub("^" + space + "::", "", fields[1] if len(fields) > 1 else "", 1)
            directory = re.sub("^[a-z]+::", "", inside, 1)
            continue
        if re.match(r"\} // namespace ", line):
            inside = ""
            continue
        if inside != "" and c.is_added(number) and not re.match(r"\s*(\*|//|/\*)", line) and \
           re.search("[^A-Za-z0-9_:](" + spellings + ")::" + directory + "::", " " + line):
            spelled.append("%s:%d: spells %s::%s:: inside %s" % (c.path(), number, short, directory, inside))
    if not spelled:
        return []
    first = spelled[0].partition(": ")[2]
    return [c.deny(spelled, "%s %s; the library namespace is already visible:" % (c.path(), first))]

check("harness_library_qualified", _harness_library_qualified, paths = within(["test", "bench"], HARNESS_EXTENSIONS),
      view = "raw", patterns = {"qualified": "::"})
example(rejects = "harness_library_qualified", path = "test/probe/probe.hpp", text = source_file("test/probe/probe.hpp", r"""namespace @project_namespace@::test::probe {
@project_include_prefix@::probe::probe_stage_t stage;
} // namespace @project_namespace@::test::probe
"""))
example(accepts = "harness_library_qualified", path = "test/probe/probe.hpp", text = source_file("test/probe/probe.hpp", r"""namespace @project_namespace@::test::probe {
probe_stage_t stage;
} // namespace @project_namespace@::test::probe
"""))

def _test_bodies_quiet(c):
    for harness_path in c.setting("stdout_harness_paths"):
        if _shell_glob_matches(c.path(), harness_path):
            return []
    prints = []
    inside_main = False
    for number, line in enumerate(c.lines(view = "code"), 1):
        if re.match(r"(int|auto)\s+main\s*\(", line):
            inside_main = True
        if inside_main:
            if line.startswith("}"):
                inside_main = False
            continue
        if not c.is_added(number):
            continue
        text = "%d:%s" % (number, line)
        if re.search(r"(^|[^A-Za-z0-9_])(print_line|fmt::println|fmt::print|printf|puts)\s*\(|(^|[^A-Za-z0-9_])std::cout([^A-Za-z0-9_]|$)|(^|[^A-Za-z0-9_])fprintf\s*\(\s*stdout([^A-Za-z0-9_]|$)", text) and \
           not re.search(r"\(\s*stderr([^A-Za-z0-9_]|$)", text):
            prints.append(text)
    if not prints:
        return []
    return [c.deny(prints, "%s prints to stdout from a test body; report failures to stderr and leave progress\n" % c.path() +
                           "            to the harness:")]

check("test_bodies_quiet", _test_bodies_quiet, paths = within(["test"], HARNESS_EXTENSIONS),
      patterns = {"print": r"print|puts|std::cout"})
example(rejects = "test_bodies_quiet", path = "test/probe/probe.hpp", text = source_file("test/probe/probe.hpp", r"""namespace @project_namespace@::test::probe {
inline void test_probe() { fmt::println("probe passed"); }
} // namespace @project_namespace@::test::probe
"""))
example(accepts = "test_bodies_quiet", path = "test/probe/probe.hpp", text = source_file("test/probe/probe.hpp", r"""namespace @project_namespace@::test::probe {
inline void test_probe() { fmt::println(stderr, "probe failed"); }
} // namespace @project_namespace@::test::probe
"""))
example(accepts = "test_bodies_quiet", path = "test/probe/probe.hpp", text = source_file("test/probe/probe.hpp", r"""namespace @project_namespace@::test::probe {
inline void test_probe() {}
} // namespace @project_namespace@::test::probe

int main() {
    fmt::println("probe passed");
    return 0;
}
"""))

check("no_test_tallies", paths = TEST_UNITS + BENCH_UNITS,
      patterns = {"tally": r"(^|[^A-Za-z0-9_.>])(failures|failures_count|tally)\s*\+=|(^|[^A-Za-z0-9_])return\s+(failures|failures_count)\s*;"},
      message = "{path} sums a tally by hand; call the checks and let run_test_case count what failed:")
example(rejects = "no_test_tallies", path = "test/probe/probe.hpp", text = source_file("test/probe/probe.hpp", r"""namespace @project_namespace@::test::probe {
inline std::size_t test_probe() {
    std::size_t failures = 0;
    failures += !expect_true(true);
    return failures;
}
} // namespace @project_namespace@::test::probe
"""))
example(accepts = "no_test_tallies", path = "test/probe/probe.hpp", text = source_file("test/probe/probe.hpp", r"""namespace @project_namespace@::test::probe {
inline void test_probe() { expect_true(true); }
} // namespace @project_namespace@::test::probe
"""))

def _harness_globals_sanctioned(c):
    mutable = []
    scoping = []
    namespaces = 0
    header = ""
    for number, line in enumerate(c.lines(view = "code"), 1):
        text = re.sub(CHARACTER_LITERAL, "''", re.sub(STRING_LITERAL, '""', line))
        if c.is_added(number) and len(scoping) == namespaces and re.match(r"\s*(static|inline)\s", text) and \
           not re.search(r"(^|[^A-Za-z0-9_])(const|constexpr|namespace|using|struct|class|union|enum)([^A-Za-z0-9_]|$)", text):
            head = re.sub(r"[=;{].*$", "", text, 1)
            for _ in range(len(head) + 1):
                if not re.search("<[^<>]*>", head):
                    break
                head = re.sub("<[^<>]*>", "", head)
            named = re.search(r"[A-Za-z_][A-Za-z0-9_]*\s*(\[[^\]]*\]\s*)*$", head)
            if "(" not in head and named:
                name = re.sub("[^A-Za-z0-9_].*$", "", named.group(0), 1)
                if name != "test_run":
                    mutable.append("line %d: %s" % (number, line))
        position = 0
        for mark in re.finditer("[{};]", text):
            character = mark.group(0)
            header = header + text[position:mark.start()]
            position = mark.end()
            if character == "{":
                scoped = 1 if re.search("(^|[^A-Za-z0-9_])(namespace|extern)([^A-Za-z0-9_]|$)", header) and "(" not in header else 0
                scoping.append(scoped)
                namespaces += scoped
            elif character == "}" and scoping:
                namespaces -= scoping.pop()
            header = ""
        header = header + text[position:] + " "
    if not mutable:
        return []
    return [c.deny(mutable, "%s keeps mutable state at namespace scope; pass it to the case as an argument, or make it\n" % c.path() +
                            "            constexpr, as test_run alone is shared:")]

check("harness_globals_sanctioned", _harness_globals_sanctioned, paths = within(["test"], HARNESS_EXTENSIONS),
      patterns = {"storage": "static|inline"})
example(rejects = "harness_globals_sanctioned", path = "test/probe/probe.hpp", text = source_file("test/probe/probe.hpp", r"""namespace @project_namespace@::test::probe {
inline std::size_t probe_calls = 0;
} // namespace @project_namespace@::test::probe
"""))
example(accepts = "harness_globals_sanctioned", path = "test/probe/probe.hpp", text = source_file("test/probe/probe.hpp", r"""namespace @project_namespace@::test::probe {
inline constexpr std::size_t probe_limit_k = 4;
inline test_run_t test_run;
} // namespace @project_namespace@::test::probe
"""))

check("harness_checks_are_functions", paths = within(["test"], HARNESS_EXTENSIONS),
      patterns = {"define": r"^\s*#\s*define\s+([a-z0-9]+_)*(expect|verify|check|require|assert)[a-z0-9_]*\("},
      message = "{path} spells a check as a macro; write a function taking\n" +
                "            std::source_location where = std::source_location::current():")
example(rejects = "harness_checks_are_functions", path = "test/probe/probe.hpp", text = source_file("test/probe/probe.hpp", r"""namespace @project_namespace@::test::probe {
#define expect_probe(condition) expect_true(condition)
} // namespace @project_namespace@::test::probe
"""))
example(accepts = "harness_checks_are_functions", path = "test/probe/probe.hpp", text = source_file("test/probe/probe.hpp", r"""namespace @project_namespace@::test::probe {
inline void expect_probe(int value, std::source_location where = std::source_location::current()) noexcept {
    expect_true(value > 0, where);
}
} // namespace @project_namespace@::test::probe
"""))

def _check_messages_are_arguments(c):
    folded = []
    depth = 0
    touched = False
    call = ""
    start = 0
    for number, line in enumerate(c.lines(view = "code"), 1):
        rest = re.sub(CHARACTER_LITERAL, "''", re.sub(STRING_LITERAL, '""', line))
        if depth > 0 and c.is_added(number):
            touched = True
        for _ in range(len(rest) + 1):
            if rest == "":
                break
            if depth == 0:
                opened = re.search(r"(^|[^A-Za-z0-9_])expect_[A-Za-z0-9_]*\s*\(", rest)
                if not opened:
                    break
                rest = rest[opened.start():]
                call = ""
                start = number
                touched = c.is_added(number)
                rest = rest[rest.find("("):]
            position = len(rest)
            for index in range(len(rest)):
                if rest[index] == "(":
                    depth += 1
                elif rest[index] == ")":
                    depth -= 1
                    if depth == 0:
                        position = index + 1
                        break
            call = call + rest[:position] + " "
            rest = rest[position:]
            if depth == 0 and touched and re.search(r'&&\s*""', call):
                folded.append("line %d: %s" % (start, line))
    if not folded:
        return []
    return [c.deny(folded, "%s folds a message into a check's condition, where it never prints; pass it as the\n" % c.path() +
                           "            trailing argument:")]

check("check_messages_are_arguments", _check_messages_are_arguments, paths = TEST_UNITS)
example(rejects = "check_messages_are_arguments", path = "test/probe/probe.hpp", text = source_file("test/probe/probe.hpp", r"""namespace @project_namespace@::test::probe {
inline void test_probe(int found) {
    expect_true(found != 0 &&
                "the key");
}
} // namespace @project_namespace@::test::probe
"""))
example(accepts = "check_messages_are_arguments", path = "test/probe/probe.hpp", text = source_file("test/probe/probe.hpp", r"""namespace @project_namespace@::test::probe {
inline void test_probe(int found) { expect_true(found != 0, "the key"); }
} // namespace @project_namespace@::test::probe
"""))

def _test_case_labels(c):
    labels = []

    def judge(text, number):
        quoted = re.match(r'\s*"[^"]*"', text)
        if not quoted:
            return
        label = re.sub('"$', "", re.sub('^[^"]*"', "", quoted.group(0), 1), 1)
        if not re.search(r"^[A-Za-z_][A-Za-z0-9_]*(::~?[A-Za-z_][A-Za-z0-9_]*)*([<(].*)?$", label):
            labels.append('line %d: "%s"' % (number, label))

    awaiting = False
    awaiting_added = False
    for number, line in enumerate(c.lines(view = "code"), 1):
        if awaiting:
            if awaiting_added or c.is_added(number):
                judge(line, number)
            awaiting = False
        rest = line
        for _ in range(len(line) + 1):
            opened = re.search(r"(run_test|start_test|run_kernel)_case\s*\(", rest)
            if not opened:
                break
            rest = rest[opened.end():]
            if re.match(r"\s*$", rest):
                awaiting = True
                awaiting_added = c.is_added(number)
            elif c.is_added(number):
                judge(rest, number)
    if not labels:
        return []
    return [c.deny(labels, "%s labels a case with prose; spell the code under test, as in test_kit(row_kit_t::haswell_k):" % c.path())]

check("test_case_labels", _test_case_labels, paths = TEST_UNITS)
example(rejects = "test_case_labels", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""int main(int argc, char** argv) {
    run_test_case(
        "Probe: empty input", test_probe);
    return 0;
}
"""))
example(accepts = "test_case_labels", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""int main(int argc, char** argv) {
    run_test_case("test_probe(probe_kind_t::empty_k)", test_probe, probe_kind_t::empty_k);
    return 0;
}
"""))

def _retired_test_vocabulary(c):
    retired = added_hit_lines(c, ["retired"] if c.path().startswith("bench/") else ["retired", "call"])
    if not retired:
        return []
    return [c.deny(retired, "%s spells a retired test name; use test_run, run_test_case, expect_*, case_stream_key and\n" % c.path() +
                            "            the read_*_setting readers:")]

check("retired_test_vocabulary", _retired_test_vocabulary, paths = TEST_UNITS + BENCH_UNITS,
      patterns = {"retired": r"(^|[^A-Za-z0-9_])(test_tally_t|suite_totals_t|test_suite_t|suite_exit_code|report_test_failures|failed_checks_t|" +
                             r"test_context_t|error_stats_section_t|random_t|random_generator_t|mix_seed|env_text|env_parsed|env_seed)([^A-Za-z0-9_]|$)|" +
                             r"(^|[^A-Za-z0-9_])(settings_t\s+const|const\s+settings_t)\s*&",
                  "call": r"(^|[^A-Za-z0-9_.>:])(report|require)\s*\("})
example(rejects = "retired_test_vocabulary", path = "test/probe/probe.hpp", text = source_file("test/probe/probe.hpp", r"""namespace @project_namespace@::test::probe {
inline void test_probe(test_context_t const& context) { expect_true(context.seed != 0); }
} // namespace @project_namespace@::test::probe
"""))
example(accepts = "retired_test_vocabulary", path = "test/probe/probe.hpp", text = source_file("test/probe/probe.hpp", r"""namespace @project_namespace@::test::probe {

/** Draws from the case's own stream, where a @c test_context_t once handed it a seed. */
inline void test_probe() { expect_true(case_stream_key() != 0); }
} // namespace @project_namespace@::test::probe
"""))

def _test_oracle_never_compiled_out(c):
    asserts = []
    code = c.lines(view = "code")
    for line in ["+" + code[number - 1] for number in added_hit_lines(c, ["assert"])]:
        text = re.sub(r"(^|[^A-Za-z0-9_])static_assert\s*\(", r"\1(", line)
        if re.search(r"(^|[^A-Za-z0-9_])([a-z0-9]+_)*assert_?\s*\(", text):
            asserts.append(text)
    if not asserts:
        return []
    return [c.deny(asserts, "%s asserts in a test, which Release builds compile out; call expect_true or expect_equal,\n" % c.path() +
                            "            which count the failure and never compile out:")]

check("test_oracle_never_compiled_out", _test_oracle_never_compiled_out, paths = TEST_UNITS, patterns = {"assert": "assert"})
example(rejects = "test_oracle_never_compiled_out", path = "test/probe/probe.hpp", text = source_file("test/probe/probe.hpp", r"""namespace @project_namespace@::test::probe {
inline void test_probe(int value) { assert(value > 0); }
} // namespace @project_namespace@::test::probe
"""))
example(accepts = "test_oracle_never_compiled_out", path = "test/probe/probe.hpp", text = source_file("test/probe/probe.hpp", r"""namespace @project_namespace@::test::probe {
inline void test_probe(int value) {
    static_assert(sizeof(int) >= 4, "The probe counts past 65535, which a 16-bit int would not hold");
    expect_true(value > 0);
}
} // namespace @project_namespace@::test::probe
"""))

def _test_undefines_ndebug(c):
    wanted = "#undef NDEBUG // ! A test's oracle must stay live in every build"
    opening = []
    in_comment = False
    for number, line in enumerate(c.lines(), 1):
        if in_comment:
            if "*/" in line:
                in_comment = False
            continue
        if re.match(r"\s*/\*", line):
            if "*/" not in line:
                in_comment = True
            continue
        if re.match(r"\s*(//|$)", line):
            continue
        if line == "#pragma once":
            break
        if line != wanted:
            opening.append("line %d: %s" % (number, line))
        break
    if not opening:
        return []
    return [c.deny(opening, "%s does not open with `#undef NDEBUG // ! A test's oracle must stay live in every build`;\n" % c.path() +
                            "            put it on the line below the file docblock, before the first #include:")]

check("test_undefines_ndebug", _test_undefines_ndebug,
      paths = within(["test"], [".c", ".cpp", ".cu", ".hip"]) + ["c/test.c", "src_stub/test.c", "cpp/test.cpp"])
TEST_HEADER = """/**
 *  @file test/probe.cpp
 *  @author Selftest
 *  @date January 1, 2026
 *  @brief One staged fixture for one rule.
 */
"""
example(rejects = "test_undefines_ndebug", path = "test/probe.cpp", text = TEST_HEADER + "#include <cstdio>\n")
example(accepts = "test_undefines_ndebug", path = "test/probe.cpp", text = TEST_HEADER + "#undef NDEBUG // ! A test's oracle must stay live in every build\n#include <cstdio>\n")

def _resolved_beside(file, header):
    """The repository path a quoted include resolves to beside the including file, `dir/../` hops folded."""
    beside = re.sub("[^/]*$", "", file, 1) + header
    for _ in range(len(beside)):
        if not re.search(r"[^/.][^/]*/\.\./", beside):
            break
        beside = re.sub(r"[^/.][^/]*/\.\./", "", beside, 1)
    return beside

def _test_includes_public(c):
    if c.path() in c.setting("private_surface_tests"):
        return []
    private = []
    code = c.lines(view = "code")
    for line in ["+" + code[number - 1] for number in added_hit_lines(c, ["quoted"])]:
        header = re.sub('".*$', "", re.sub('^[^"]*"', "", line, 1), 1)
        beside = _resolved_beside(c.path(), header)
        if re.search(r"\.(c|cc|cpp|cxx)$", header):
            private.append(line)
        elif c.read("index", beside) != None:
            if beside.startswith("src/"):
                private.append(line)
        elif c.read("index", "src/" + header) != None:
            private.append(line)
    if not private:
        return []
    return [c.deny(private, "%s includes past the public surface; include the public header, or waive the unit in\n" % c.path() +
                            "            private_surface_tests with its reason under CONTRIBUTING's \"Private Surface Waivers\":")]

check("test_includes_public", _test_includes_public, paths = within(["test", "bench"], HARNESS_C_EXTENSIONS),
      patterns = {"quoted": r'^\s*#\s*include\s*"'})
example(rejects = "test_includes_public", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""#include "@project_include_prefix@/probe.cpp"
"""))
example(accepts = "test_includes_public", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""#include "@project_include_prefix@/probe.hpp"
"""))

def _pytest_skip_in_scaffolding(c):
    scaffolding = c.setting("python_test_scaffolding_paths")
    if c.path() in scaffolding:
        return []
    skips = [line for line in added_hit_lines(c, ["skip"]) if not c.has("comment", line)]
    if not skips:
        return []
    return [c.deny(skips, "%s skips from inside a test; mark it with skipif, or decide the skip in a fixture in\n" % c.path() +
                          "            %s:" % ", ".join(scaffolding))]

check("pytest_skip_in_scaffolding", _pytest_skip_in_scaffolding, paths = PYTHON_TESTS, view = "raw",
      patterns = {"skip": r"(^|[^A-Za-z0-9_.])pytest\.skip\s*\(", "comment": r"^\s*#"})
example(rejects = "pytest_skip_in_scaffolding", path = "test/probe.py", text = source_file("test/probe.py", "import pytest\n\n\ndef test_probe():\n    \"\"\"Probes nothing.\"\"\"\n    pytest.skip(\"needs NumPy\")\n"))
example(accepts = "pytest_skip_in_scaffolding", path = "test/conftest.py", text = source_file("test/conftest.py", "import pytest\n\n\n@pytest.fixture\ndef device():\n    \"\"\"A GPU device, or a skip where the machine has none.\"\"\"\n    pytest.skip(\"no GPU device\")\n"), settings = {"python_test_scaffolding_paths": ["test/conftest.py"]})

PARAMETRIZE_REFUSED = ["dims", "dimensions", "ndims", "dim", "n", "size", "num_vectors", "batch_size", "list_length",
                       "input_dtype", "numpy_dtype", "dtype_str"]

def _parametrize_names_end(text):
    """Whether the text after `parametrize(` holds its whole first argument, the axis names."""
    text = re.sub(r"^\s*", "", text, 1)
    if text.startswith('"'):
        return re.match('"[^"]*"', text) != None
    if text.startswith("'"):
        return re.match("'[^']*'", text) != None
    if re.match(r"[(\[]", text):
        return re.match(r"[(\[][^\])]*[\])]", text) != None
    return text != ""

def _parametrize_axis_names(c):
    synonyms = []
    pending = ""
    pending_lines = 0
    start = 0
    touched = False
    for number, line in enumerate(c.lines(), 1):
        if pending_lines > 0:
            pending = pending + " " + line
            touched = touched or c.is_added(number)
            pending_lines += 1
        if pending_lines == 0:
            opened = re.search(r"parametrize\s*\(", line)
            if opened:
                pending = line[opened.end():]
                start = number
                touched = c.is_added(number)
                pending_lines = 1
        if pending_lines > 0 and (_parametrize_names_end(pending) or pending_lines > 3):
            if touched:
                text = re.sub(r"^\s*", "", pending, 1)
                names = re.match(r"(\"[^\"]*\"|'[^']*'|[(\[][^\])]*[\])])", text)
                if names:
                    for name in re.split("[^A-Za-z0-9_]+", names.group(0)):
                        if name in PARAMETRIZE_REFUSED:
                            synonyms.append("line %d: parametrizes %s" % (start, name))
            pending_lines = 0
    if not synonyms:
        return []
    return [c.deny(synonyms, "%s names a parametrize axis with a refused synonym; write ndim, count or dtype:" % c.path())]

check("parametrize_axis_names", _parametrize_axis_names, paths = PYTHON_TESTS, view = "raw")
example(rejects = "parametrize_axis_names", path = "test/probe.py", text = source_file("test/probe.py", "import pytest\n\n\n@pytest.mark.parametrize(\n    (\"dtype\", \"dims\"),\n    [(\"f32\", 3)],\n)\ndef test_probe(dtype, dims):\n    \"\"\"Probes one shape.\"\"\"\n    assert dims > 0\n"))
example(accepts = "parametrize_axis_names", path = "test/probe.py", text = source_file("test/probe.py", "import pytest\n\n\n@pytest.mark.parametrize((\"dtype\", \"ndim\"), [(\"f32\", 3)])\ndef test_probe(dtype, ndim):\n    \"\"\"Probes one shape.\"\"\"\n    assert ndim > 0\n"))

check("python_seeds_from_fixture", paths = PYTHON_TESTS, view = "raw", unless = ["comment"],
      patterns = {"seed": r"(default_rng|random\.Random)\s*\(\s*[0-9]|(^|[^A-Za-z0-9_])(np|numpy)\.random\.seed\s*\(", "comment": r"^\s*#"},
      message = "{path} seeds a generator with a literal; draw from the seed or rng fixture in conftest.py:")
example(rejects = "python_seeds_from_fixture", path = "test/probe.py", text = source_file("test/probe.py", "import random\n\n\ndef test_probe():\n    \"\"\"Draws one value.\"\"\"\n    assert random.Random(7).random() < 1\n"))
example(accepts = "python_seeds_from_fixture", path = "test/probe.py", text = source_file("test/probe.py", "\ndef test_probe(rng):\n    \"\"\"Draws one value from the test's own generator.\"\"\"\n    assert rng.random() < 1\n"))

def _rust_test_lines(lines):
    """Pairs each Rust line with whether it sits inside a `#[cfg(test)]` module and its text without comments or strings."""
    marked = []
    gated = False
    depth = 0
    module_depth = 0
    for line in lines:
        code = re.sub(STRING_LITERAL, '""', re.sub("//.*$", "", line, 1))
        tests = module_depth > 0
        if re.search(r"#\[cfg\((all\()?test[,)]", code):
            gated = True
        if gated and re.search(r"(^|[^A-Za-z0-9_])mod\s+[A-Za-z0-9_]+\s*\{", code):
            gated = False
            module_depth = depth + 1
        elif gated and not re.match(r"\s*(#\[.*)?$", code):
            gated = False
        depth += code.count("{") - code.count("}")
        if module_depth > depth:
            module_depth = 0
        marked.append([tests, code])
    return marked

def _rust_skips_announced(c):
    silent = []
    else_opened = False
    lines = c.lines()
    for number, marking in enumerate(_rust_test_lines(lines), 1):
        tests = marking[0]
        code = marking[1]
        if tests and c.is_added(number) and (re.search(r"else\s*\{\s*return\s*(;|\}|Ok\(\(\)\))", code) or
                                             (else_opened and re.match(r"\s*return\s*(Ok\(\(\)\))?\s*;?\s*$", code))):
            silent.append("line %d: %s" % (number, lines[number - 1]))
        else_opened = tests and re.search(r"else\s*\{\s*$", code) != None
    if not silent:
        return []
    return [c.deny(silent, "%s returns early from a Rust test in silence; announce the skip with\n" % c.path() +
                           "            return skipped(\"<reason>\") from testing.rs:")]

check("rust_skips_announced", _rust_skips_announced, paths = ["*.rs"], view = "raw", patterns = {"return": "return"})
example(rejects = "rust_skips_announced", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""#[cfg(test)]
mod tests {
    #[test]
    fn probes_the_first_device() {
        let Some(device) = first_device() else { return };
        assert!(device.ready());
    }
}
"""))
example(accepts = "rust_skips_announced", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""#[cfg(test)]
mod tests {
    #[test]
    fn probes_the_first_device() {
        let Some(device) = first_device() else { return skipped("no GPU device") };
        assert!(device.ready());
    }
}
"""))

def _rust_seeds_from_streams(c):
    lines = c.lines()
    seeds = []
    for number, marking in enumerate(_rust_test_lines(lines), 1):
        if marking[0] and c.is_added(number) and re.search(r"seed_from_u64\s*\(\s*[0-9]", marking[1]):
            seeds.append("line %d: %s" % (number, lines[number - 1]))
    if not seeds:
        return []
    return [c.deny(seeds, "%s seeds a Rust test with a literal; seed from case_stream_key(index) in testing.rs:" % c.path())]

check("rust_seeds_from_streams", _rust_seeds_from_streams, paths = ["*.rs"], view = "raw",
      patterns = {"seed": "seed_from_u64"})
example(rejects = "rust_seeds_from_streams", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""#[cfg(test)]
mod tests {
    #[test]
    fn draws_below_the_bound() {
        let mut generator = ChaCha8Rng::seed_from_u64(42);
        assert!(generator.next_u64() >= 0);
    }
}
"""))
example(accepts = "rust_seeds_from_streams", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""#[cfg(test)]
mod tests {
    #[test]
    fn draws_below_the_bound() {
        let mut generator = ChaCha8Rng::seed_from_u64(case_stream_key(0));
        assert!(generator.next_u64() >= 0);
    }
}
"""))

def _mojo_skips_through_helper(c):
    printed = []
    helper = False
    for number, line in enumerate(c.lines(), 1):
        if re.match(r"(def|fn)\s+_skipped\s*\(", line):
            helper = True
            continue
        if helper and re.match(r"[^\s]", line):
            helper = False
        if not helper and c.is_added(number) and re.search(r"print\s*\(\s*\"skipped", line):
            printed.append("line %d: %s" % (number, line))
    if not printed:
        return []
    return [c.deny(printed, "%s prints a skip by hand; call _skipped(reason) from the Shared Testing region:" % c.path())]

check("mojo_skips_through_helper", _mojo_skips_through_helper, paths = ["*.mojo"], view = "raw",
      patterns = {"skipped": "skipped"})
example(rejects = "mojo_skips_through_helper", path = "mojo/probe.mojo", text = source_file("mojo/probe.mojo", "def test_probe() raises:\n    \"\"\"Probes nothing.\"\"\"\n    print(\"skipped: needs a GPU\")\n"))
example(accepts = "mojo_skips_through_helper", path = "mojo/probe.mojo", text = source_file("mojo/probe.mojo", "def _skipped(reason: String):\n    \"\"\"Announces a skipped test.\"\"\"\n    print(\"skipped:\", reason)\n\n\ndef test_probe() raises:\n    \"\"\"Probes nothing.\"\"\"\n    _skipped(\"needs a GPU\")\n"))

def _tests_avoid_serial_references(c):
    if c.path() in c.setting("private_surface_tests") or re.search(r"/cross_serial\.\w+$", c.path()):
        return []
    serial_uses = []
    pending = []
    statement = ""
    for number, text in enumerate(c.lines(view = "code"), 1):
        pending.append([number, text])
        statement += text + "\n"
        if not (re.search(r"[;{}]\s*$", text) or re.match(r"\s*#", text)):
            continue
        subject = re.search(r'"[^"\n]*_serial[^A-Za-z0-9_]', statement) != None
        for held in pending:
            if not c.is_added(held[0]):
                continue
            if (re.match(r'\s*#\s*include\s*[<"](numkong|stringzilla)/[a-z0-9_]+/serial\.h[>"]', held[1]) or
                (not subject and re.search(r"(^|[^A-Za-z0-9_])(nk|sz)_[a-z0-9_]+_serial_?([^A-Za-z0-9_]|$)", held[1])) or
                re.search(r"[A-Za-z0-9]_(oracle|naive|golden)([^A-Za-z0-9]|$)", held[1])):
                serial_uses.append("line %d: %s" % (held[0], held[1]))
        statement = ""
        pending = []
    if not serial_uses:
        return []
    return [c.deny(serial_uses, "%s includes a serial header, names a serial kernel outside its own registration, or names an\n" % c.path() +
                                "            _oracle, _naive or _golden helper; compare against the family's <verb>_reference and set up\n" +
                                "            through the public dispatched exports:")]

check("tests_avoid_serial_references", _tests_avoid_serial_references, paths = within(["test", "bench"], HARNESS_C_EXTENSIONS),
      patterns = {"serial": "serial|_oracle|_naive|_golden"})
example(accepts = "tests_avoid_serial_references", path = "test/cross_serial.cpp", text = source_file("test/cross_serial.cpp", r"""constexpr probe_kernels_t probe_serial {sz_probe_serial};
"""))
example(rejects = "tests_avoid_serial_references", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""#include <@sibling_projects@/probe/serial.h>
"""))
example(rejects = "tests_avoid_serial_references", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""int probe_reference(int value) { return sz_probe_serial(value); }
"""))
example(rejects = "tests_avoid_serial_references", path = "bench/probe.cpp", text = source_file("bench/probe.cpp", r"""int probe_pack(int value) { return nk_probe_pack_f32_serial_(value); }
"""))
example(rejects = "tests_avoid_serial_references", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""int probe_naive(int value) { return value; }
"""))
example(accepts = "tests_avoid_serial_references", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""int probe_reference(int value) { return value; }
void probe_register(section_t &check) {
    check("probe_f32_serial", test_probe<f32_t>, nk_probe_size_f32_serial,
          nk_probe_f32_serial);
}
"""))

_format_trait = r"::(max_exponent|min_exponent|mantissa_bits|exponent_bits|digits)\b(\s*\(\))?"

def _format_traits_meet_named_types(c):
    """Flags added lines that compare a format trait with a bare number, or let one pick a literal scale."""
    lines = added_hit_lines(c, ["bare", "picked"])
    if not lines:
        return []
    return [c.deny(lines, "%s compares a format trait with a bare number, or lets one pick a literal scale; compare it with\n" % c.path() +
                          "            a named type's trait, as f64_t::max_exponent(), or derive the scale from the case's data:")]

check("format_traits_meet_named_types", _format_traits_meet_named_types, paths = C_SOURCES, view = "code", patterns = {
    "bare": _format_trait + r"\s*(<=?|>=?|==|!=)\s*[-+]?[0-9]+\b\s*($|[);,&|?:])|" +
            r"(^|[(&|,?:=]\s*|\breturn\s+)[-+]?[0-9]+\s*(<=?|>=?|==|!=)\s*[A-Za-z_][A-Za-z0-9_:<>]*" + _format_trait,
    "picked": _format_trait + r"\s*(<=?|>=?|==|!=)[^;?]*(\?|\)\s*return\b)[^;]*\b0x[0-9a-fA-F.]+[pP][-+]?[0-9]+",
})
example(rejects = "format_traits_meet_named_types", path = "test/probe.cpp", text = source_file("test/probe.cpp", "void test_probe() {\n    if constexpr (scalar_t::max_exponent() > 1023) run();\n}\n"))
example(rejects = "format_traits_meet_named_types", path = "test/probe.cpp", text = source_file("test/probe.cpp", "void test_probe() {\n    if constexpr (std::numeric_limits<scalar_t>::max_exponent > 1023) run();\n}\n"))
example(rejects = "format_traits_meet_named_types", path = "test/probe.cpp", text = source_file("test/probe.cpp", "void test_probe() {\n    if constexpr (scalar_t::mantissa_bits() >= 40) run();\n}\n"))
example(rejects = "format_traits_meet_named_types", path = "test/probe.cpp", text = source_file("test/probe.cpp", "double probe() {\n    return scalar_t::max_exponent() <= 2 * 66 ? 0x1p66 : 0x1p121;\n}\n"))
example(accepts = "format_traits_meet_named_types", path = "test/probe.cpp", text = source_file("test/probe.cpp", "void test_probe() {\n    if constexpr (scalar_t::max_exponent() >= f64_t::max_exponent()) run();\n}\n"))
example(accepts = "format_traits_meet_named_types", path = "test/probe.cpp", text = source_file("test/probe.cpp", "void test_probe() {\n    if constexpr (2 * scalar_t::max_exponent() > reference_t::max_exponent()) run();\n}\n"))
example(rejects = "format_traits_meet_named_types", path = "test/probe.cpp", text = source_file("test/probe.cpp", "void test_probe() {\n    if constexpr (scalar_t::min_exponent() < -125) run();\n}\n"))
example(rejects = "format_traits_meet_named_types", path = "test/probe.cpp", text = source_file("test/probe.cpp", "bool probe() {\n    return 1023 < scalar_t::max_exponent();\n}\n"))
example(rejects = "format_traits_meet_named_types", path = "test/probe.cpp", text = source_file("test/probe.cpp", "void test_probe() {\n    if constexpr (scalar_t::max_exponent() > +1023) run();\n}\n"))
example(rejects = "format_traits_meet_named_types", path = "test/probe.cpp", text = source_file("test/probe.cpp", "double probe() {\n    return scalar_t::max_exponent() < f32_t::max_exponent() ? 0x1p66 : 0x1p121;\n}\n"))
example(accepts = "format_traits_meet_named_types", path = "test/probe.cpp", text = source_file("test/probe.cpp", "void test_probe() {\n    if constexpr (scalar_t::max_exponent() < 2 * reference_t::max_exponent()) run();\n}\n"))
example(accepts = "format_traits_meet_named_types", path = "test/probe.cpp", text = source_file("test/probe.cpp", "void test_probe() {\n    if constexpr (f64_t::max_exponent() - 1 > scalar_t::max_exponent()) run();\n}\n"))
example(accepts = "format_traits_meet_named_types", path = "test/probe.cpp", text = source_file("test/probe.cpp", "double probe(int sign) {\n    return f64_t::digits + (sign > 0 ? 0x1p16 : 0x1p18);\n}\n"))
example(accepts = "format_traits_meet_named_types", path = "include/probe/serial.h", text = source_file("include/probe/serial.h", "int probe(int digits) { return ++digits > 8; }\n"))
example(accepts = "format_traits_meet_named_types", path = "test/probe.cpp",
        head = source_file("test/probe.cpp", "void test_probe() {\n    if constexpr (scalar_t::max_exponent() > 1023) run();\n}\n"),
        text = source_file("test/probe.cpp", "void test_probe() {\n    if constexpr (scalar_t::max_exponent() > 1023) run();\n    run();\n}\n"))

# endregion Shared Harnesses

# region Shared Gates

def _in_gated_sources(c):
    """Whether the path sits under one of the directories whose C and C++ sources the gates judge."""
    return any([c.path().startswith(directory + "/") for directory in c.setting("gated_source_directories")])

def _control_nesting_records(c, limit):
    """Reads the file with comments and literal contents blanked and lists its nesting findings.

    `["D", line, depth]` marks a line whose control flow nests `limit` deep or more, `["N", line]` an `if constexpr`
    inside another's branch, and `["R", line, condition_line]` a `requires` inside an `if constexpr` condition.
    A brace-less `if` whose body is one `continue`, `break`, `return` or `goto` on the same line is an early exit, so
    its line stays at the enclosing depth unless an `else` follows it.
    """
    records = []
    scalar = {"top": 0, "depth": 0, "constant_depth": 0, "conditions": 0, "condition_line": 0, "settled": False,
              "line_depth": -1, "line": 0, "levels": 0}
    frame_kind = {}
    frame_control = {}
    frame_constant = {}
    state = {}
    closed = {}
    closed_constant = {}
    condition = {}
    body_kind = {}
    frame_header = {}
    pending_kind = {}
    pending_constant = {}
    pending_line = {}
    pending_chained = {}
    frame_guard = {}
    closed_guard = {}
    saved = {}

    def push(kind, control, constant):
        top = scalar["top"] + 1
        scalar["top"] = top
        frame_kind[top] = kind
        frame_control[top] = control
        frame_constant[top] = constant
        state[top] = ""
        closed[top] = ""
        closed_constant[top] = 0
        condition[top] = 0
        frame_guard[top] = None
        scalar["depth"] += control
        scalar["constant_depth"] += constant

    def pop():
        top = scalar["top"]
        scalar["depth"] -= frame_control.get(top, 0)
        scalar["constant_depth"] -= frame_constant.get(top, 0)
        scalar["conditions"] -= condition.get(top, 0)
        scalar["top"] = top - 1

    def close_frame():
        top = scalar["top"]
        kind = body_kind.get(top, "")
        constant = frame_constant.get(top, 0)
        guard = frame_guard.get(top)
        pop()
        closed[scalar["top"]] = kind
        closed_constant[scalar["top"]] = constant
        closed_guard[scalar["top"]] = guard

    def close_braceless():
        for _ in range(scalar["top"]):
            if not (scalar["top"] > 0 and frame_kind.get(scalar["top"], "") == "braceless"):
                break
            close_frame()

    def continues(token):
        last = closed.get(scalar["top"], "")
        return (token == "else" and last == "if") or (token == "catch" and last == "try") or \
               (token == "while" and last == "do")

    def close_braceless_before(token):
        for _ in range(scalar["top"]):
            if not (scalar["top"] > 0 and frame_kind.get(scalar["top"], "") == "braceless" and not continues(token)):
                break
            close_frame()

    def open_body(braced, token = ""):
        top = scalar["top"]
        constant = pending_constant.get(top, 0)
        kind = pending_kind.get(top, "")
        guard = (not braced and kind == "if" and token in ["continue", "break", "return", "goto"] and
                 not pending_chained.get(top, False) and pending_line.get(top, 0) == scalar["line"])
        depth = scalar["depth"] + 1
        state[top] = ""
        closed[top] = ""
        push("control" if braced else "braceless", 0 if guard else 1, constant)
        body_kind[scalar["top"]] = kind
        if guard:
            frame_guard[scalar["top"]] = [scalar["line"], depth]

    def note():
        if scalar["depth"] > scalar["line_depth"]:
            scalar["line_depth"] = scalar["depth"]

    def word(token):
        top = scalar["top"]
        if state.get(top, "") == "armed" and pending_kind.get(top, "") == "else" and token == "if":
            state[top] = "await"
            pending_kind[top] = "if"
            pending_chained[top] = True
            scalar["settled"] = False
            return
        if state.get(top, "") == "armed":
            open_body(False, token)
        if scalar["settled"]:
            close_braceless_before(token)
        scalar["settled"] = False
        note()
        top = scalar["top"]
        if state.get(top, "") == "await" and pending_kind.get(top, "") == "if" and (token == "constexpr" or token == "consteval"):
            if token == "constexpr":
                pending_constant[top] = 1
                if scalar["constant_depth"] > 0:
                    records.append(["N", scalar["line"]])
            return
        if token == "requires" and scalar["conditions"] > 0:
            records.append(["R", scalar["line"], scalar["condition_line"]])
        if token == "else":
            guard = closed_guard.get(top) if closed.get(top, "") == "if" else None
            if guard and guard[0] == scalar["line"]:
                scalar["line_depth"] = max(scalar["line_depth"], guard[1])
            elif guard and guard[1] >= limit:
                records.append(["D", guard[0], guard[1]])
            if closed.get(top, "") == "if":
                state[top] = "armed"
                pending_kind[top] = "else"
                pending_constant[top] = closed_constant.get(top, 0)
            closed[top] = ""
            return
        if token == "catch":
            if closed.get(top, "") == "try":
                state[top] = "await"
                pending_kind[top] = "try"
                pending_constant[top] = 0
            closed[top] = ""
            return
        if token == "while" and closed.get(top, "") == "do":
            state[top] = "tail"
            closed[top] = ""
            return
        closed[top] = ""
        if token == "if" or token == "for" or token == "while" or token == "switch":
            state[top] = "await"
            pending_kind[top] = "if" if token == "if" else "loop"
            pending_constant[top] = 0
            pending_line[top] = scalar["line"]
            pending_chained[top] = False
        elif token == "do" or token == "try":
            state[top] = "armed"
            pending_kind[top] = token
            pending_constant[top] = 0

    def punctuation(character):
        if character != "{" and state.get(scalar["top"], "") == "armed":
            open_body(False)
        if scalar["settled"] and character != "}" and character != ";":
            close_braceless()
            scalar["settled"] = False
        top = scalar["top"]
        if character == "(":
            header = state.get(top, "") == "await" or state.get(top, "") == "tail"
            if header:
                state[top] = "header" if state[top] == "await" else "tail header"
            note()
            push("paren", 0, 0)
            frame_header[scalar["top"]] = header
            if header and state.get(top, "") == "header" and pending_constant.get(top, 0):
                condition[scalar["top"]] = 1
                scalar["conditions"] += 1
                scalar["condition_line"] = scalar["line"]
        elif character == ")":
            note()
            for _ in range(scalar["top"]):
                if not (scalar["top"] > 0 and frame_kind.get(scalar["top"], "") != "paren"):
                    break
                pop()
            if scalar["top"] > 0:
                header = frame_header.get(scalar["top"], False)
                pop()
                top = scalar["top"]
                if header and state.get(top, "") == "header":
                    state[top] = "armed"
                elif header and state.get(top, "") == "tail header":
                    state[top] = ""
        elif character == "{":
            note()
            if state.get(top, "") == "armed" or state.get(top, "") == "await":
                open_body(True)
            else:
                push("brace", 0, 0)
            scalar["settled"] = False
        elif character == "}":
            close_braceless()
            top = scalar["top"]
            if top > 0 and frame_kind.get(top, "") != "paren":
                kind = body_kind.get(top, "") if frame_kind.get(top, "") == "control" else ""
                constant = frame_constant.get(top, 0)
                pop()
                closed[scalar["top"]] = kind
                closed_constant[scalar["top"]] = constant
                closed_guard[scalar["top"]] = None
                scalar["settled"] = kind != ""
            note()
        elif character == ";":
            note()
            if frame_kind.get(top, "") == "paren":
                return
            state[top] = ""
            if frame_kind.get(top, "") == "braceless":
                close_frame()
                scalar["settled"] = True
        else:
            note()

    def save(level):
        frames = []
        for frame in range(1, scalar["top"] + 1):
            frames.append([frame_kind.get(frame, ""), frame_control.get(frame, 0), frame_constant.get(frame, 0),
                           state.get(frame, ""), body_kind.get(frame, ""), frame_header.get(frame, False),
                           pending_kind.get(frame, ""), pending_constant.get(frame, 0), condition.get(frame, 0)])
        saved[level] = [scalar["top"], scalar["depth"], scalar["constant_depth"], scalar["conditions"], state.get(0, ""), frames]

    def restore(level):
        snapshot = saved[level]
        scalar["top"] = snapshot[0]
        scalar["depth"] = snapshot[1]
        scalar["constant_depth"] = snapshot[2]
        scalar["conditions"] = snapshot[3]
        state[0] = snapshot[4]
        scalar["settled"] = False
        for frame in range(1, scalar["top"] + 1):
            values = snapshot[5][frame - 1]
            frame_kind[frame] = values[0]
            frame_control[frame] = values[1]
            frame_constant[frame] = values[2]
            state[frame] = values[3]
            body_kind[frame] = values[4]
            frame_header[frame] = values[5]
            pending_kind[frame] = values[6]
            pending_constant[frame] = values[7]
            condition[frame] = values[8]

    continued = False
    for number, line in enumerate(blank(c.lines(view = "code"), "literals"), 1):
        scalar["line"] = number
        if continued:
            continued = re.search(r"\\\s*$", line) != None
            continue
        if re.match(r"\s*#", line):
            continued = re.search(r"\\\s*$", line) != None
            if re.match(r"\s*#\s*if", line):
                scalar["levels"] += 1
                save(scalar["levels"])
            elif re.match(r"\s*#\s*el", line) and scalar["levels"]:
                restore(scalar["levels"])
            elif re.match(r"\s*#\s*endif", line) and scalar["levels"]:
                scalar["levels"] -= 1
            continue
        scalar["line_depth"] = -1
        for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[0-9][A-Za-z0-9_.']*|::|[^\s]", line):
            if token[0] in IDENTIFIER_STARTS or token == "::":
                word(token)
            elif token[0] in DIGITS:
                word("0")
            else:
                punctuation(token)
        if scalar["line_depth"] >= limit:
            records.append(["D", number, scalar["line_depth"]])
    return records

def _constexpr_conditions_named(c):
    if not _in_gated_sources(c):
        return []
    code = c.lines(view = "code")
    shown = {}
    inline_probes = []
    for record in _control_nesting_records(c, 4):
        if record[0] == "R" and (c.is_added(record[1]) or c.is_added(record[2])) and record[2] not in shown:
            shown[record[2]] = True
            inline_probes.append("line %d: %s" % (record[2], code[record[2] - 1]))
    if not inline_probes:
        return []
    return [c.deny(inline_probes, "%s writes a requires expression inside an if constexpr condition; name it as a concept and\n" % c.path() +
                                  "            branch on the name, or constrain an overload with it:")]

check("constexpr_conditions_named", _constexpr_conditions_named, paths = C_SOURCES,
      patterns = {"requires": r"\brequires\b", "constexpr": r"\bconstexpr\b"})
example(rejects = "constexpr_conditions_named", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""template <typename value_type_>
inline void probe(value_type_ &value) noexcept {
    if constexpr (requires { value.reset(); }) value.reset();
}
"""))
example(accepts = "constexpr_conditions_named", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""template <typename value_type_>
concept a_resettable = requires(value_type_ &value) { value.reset(); };

template <typename value_type_>
inline void probe(value_type_ &value) noexcept {
    if constexpr (a_resettable<value_type_>) value.reset();
}
"""))

def _constexpr_branches_flat(c):
    if not _in_gated_sources(c):
        return []
    code = c.lines(view = "code")
    nested = ["line %d: %s" % (record[1], code[record[1] - 1]) for record in _control_nesting_records(c, 4)
              if record[0] == "N" and c.is_added(record[1])]
    if not nested:
        return []
    return [c.deny(nested, "%s nests an if constexpr inside another's branch; branch once, and move the inner choice\n" % c.path() +
                           "            into a constrained overload or a named constexpr bool:")]

check("constexpr_branches_flat", _constexpr_branches_flat, paths = C_SOURCES, patterns = {"constexpr": r"\bconstexpr\b"})
example(rejects = "constexpr_branches_flat", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""template <typename value_type_>
inline int probe() noexcept {
    if constexpr (sizeof(value_type_) == 4) {
        if constexpr (alignof(value_type_) == 4) return 1;
        return 2;
    }
    return 0;
}
"""))
example(accepts = "constexpr_branches_flat", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""template <typename value_type_>
inline int probe() noexcept {
    if constexpr (sizeof(value_type_) == 4) return 1;
    else if constexpr (sizeof(value_type_) == 8) return 2;
    else return 0;
}
"""))

def _constexpr_nesting(c):
    if not _in_gated_sources(c):
        return []
    code = c.lines(view = "code")
    deep = ["line %d, depth %d: %s" % (record[1], record[2], code[record[1] - 1]) for record in _control_nesting_records(c, 4)
            if record[0] == "D" and c.is_added(record[1])]
    if not deep:
        return []
    return [c.deny(deep, "%s nests control flow 4 deep; return early, extract the inner loop into a named function,\n" % c.path() +
                         "            or split an overload per case:")]

check("constexpr_nesting", _constexpr_nesting, paths = C_SOURCES)
example(accepts = "constexpr_nesting", path = "include/@project_include_prefix@/probe.hpp", head = source_file("include/@project_include_prefix@/probe.hpp", r"""inline int probe(int const *values, int count) noexcept {
    int total = 0;
    for (int first = 0; first != count; ++first) {
        for (int second = 0; second != count; ++second) {
            for (int third = 0; third != count; ++third) {
                for (int fourth = 0; fourth != count; ++fourth)
                    for (int fifth = 0; fifth != count; ++fifth)
                        total += values[fifth];
            }
        }
    }
    return total;
}
"""), text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline int probe(int const *values, int count) noexcept {
    int total = 0;
    for (int first = 0; first != count; ++first) {
        for (int second = 0; second != count; ++second) {
            for (int third = 0; third != count; ++third) {
                for (int fourth = 0; fourth != count; ++fourth)
                    for (int fifth = 0; fifth != count; ++fifth)
                        total += values[fifth];
                total -= values[third];
            }
        }
    }
    return total;
}
"""))
example(rejects = "constexpr_nesting", path = "include/@project_include_prefix@/probe.hpp", head = source_file("include/@project_include_prefix@/probe.hpp", r"""inline int probe(int const *values, int count) noexcept {
    int total = 0;
    for (int first = 0; first != count; ++first) {
        for (int second = 0; second != count; ++second) {
            for (int third = 0; third != count; ++third) {
                for (int fourth = 0; fourth != count; ++fourth)
                    for (int fifth = 0; fifth != count; ++fifth)
                        total += values[fifth];
            }
        }
    }
    return total;
}
"""), text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline int probe(int const *values, int count) noexcept {
    int total = 0;
    for (int first = 0; first != count; ++first) {
        for (int second = 0; second != count; ++second) {
            for (int third = 0; third != count; ++third) {
                for (int fourth = 0; fourth != count; ++fourth)
                    for (int fifth = 0; fifth != count; ++fifth)
                        total += values[fifth] * 2;
            }
        }
    }
    return total;
}
"""))
example(accepts = "constexpr_nesting", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline int probe(int const *values, int count) noexcept {
    int total = 0;
    for (int first = 0; first != count; ++first)
        for (int second = 0; second != count; ++second)
            for (int third = 0; third != count; ++third) {
                if (first + second + third >= count) continue;
                total += values[first] * values[second] * values[third];
            }
    return total;
}
"""))
example(rejects = "constexpr_nesting", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline int probe(int const *values, int count) noexcept {
    int total = 0;
    for (int first = 0; first != count; ++first)
        for (int second = 0; second != count; ++second)
            for (int third = 0; third != count; ++third) {
                if (first + second + third >= count) { continue; }
                total += values[first] * values[second] * values[third];
            }
    return total;
}
"""))
example(rejects = "constexpr_nesting", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline int probe(int const *values, int count) noexcept {
    int total = 0;
    for (int first = 0; first != count; ++first)
        for (int second = 0; second != count; ++second)
            for (int third = 0; third != count; ++third) {
                if (first + second + third >= count) total = 0;
                total += values[first] * values[second] * values[third];
            }
    return total;
}
"""))
example(rejects = "constexpr_nesting", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline int probe(int const *values, int count) noexcept {
    int total = 0;
    for (int first = 0; first != count; ++first)
        for (int second = 0; second != count; ++second)
            for (int third = 0; third != count; ++third) {
                if (first + second + third >= count) return total;
                else total += 1;
                total += values[first] * values[second] * values[third];
            }
    return total;
}
"""))
example(rejects = "constexpr_nesting", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline int probe(int const *values, int count) noexcept {
    int total = 0;
    for (int first = 0; first != count; ++first)
        for (int second = 0; second != count; ++second)
            if (values[first] < values[second])
                while (total < values[second]) ++total;
    return total;
}
"""))
example(rejects = "constexpr_nesting", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline int probe(int const *values, int count) noexcept {
    int total = 0;
    for (int first = 0; first != count; ++first) {
        switch (values[first]) {
        case 0: break;
        default:
            if (total < count) {
                do { ++total; } while (total < values[first]);
            }
        }
    }
    return total;
}
"""))
example(accepts = "constexpr_nesting", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline int probe(int const *values, int count) noexcept {
    int total = 0;
    for (int first = 0; first != count; ++first) {
        auto add = [&](int value) noexcept {
            if (value > 0) total += value;
        };
        if (values[first] > 0) {
#if defined(PROBE_WIDE)
            for (int second = 0; second != count; ++second) add(values[second]);
#else
            for (int second = 0; second != first; ++second) add(values[second]);
#endif
        }
        else if (values[first] < 0) {
            if (total > 0) --total;
        }
        else {
            if (total < 0) ++total;
        }
    }
    return total;
}
"""))
example(accepts = "constexpr_nesting", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline int probe(int const *values, int count) noexcept {
    int total = 0;
    for (int first = 0; first != count; ++first) {
        if (total == 0)
            for (int second = 0; second != count; ++second) total += values[second];
        while (total > count) {
            if (total > 0) --total;
        }
        if (values[first] > 0)
            for (int second = 0; second != first; ++second) total += values[second];
        else if (total < 0)
            do ++total; while (total < 0);
    }
    return total;
}
"""))
example(accepts = "constexpr_nesting", path = "test/probe/probe.hpp", text = source_file("test/probe/probe.hpp", r"""namespace @project_namespace@::test::probe {
inline int probe(int const *values, int count) noexcept {
    int total = 0;
    for (int first = 0; first != count; ++first)
        for (int second = 0; second != count; ++second)
            if (values[first] < values[second])
                while (total < values[second]) ++total;
    return total;
}
} // namespace @project_namespace@::test::probe
"""))
DEEP_LOOPS = """inline int probe(int const *values, int count) noexcept {
    int total = 0;
    for (int first = 0; first != count; ++first)
        for (int second = 0; second != count; ++second)
            if (values[first] < values[second])
                while (total < values[second]) ++total;
    return total;
}
"""
example(accepts = "constexpr_nesting", path = "include/@project_include_prefix@/probe.hpp",
        head = source_file("include/@project_include_prefix@/probe.hpp", DEEP_LOOPS),
        text = source_file("include/@project_include_prefix@/probe.hpp", DEEP_LOOPS.replace("return total;", "return total + 1;")))

def _enable_if_and_tags_absent(c):
    if not _in_gated_sources(c):
        return []
    selectors = added_hit_lines(c, ["selector"])
    if not selectors:
        return []
    return [c.deny(selectors, "%s picks an overload through enable_if or a tag type; put a requires clause on the overload\n" % c.path() +
                              "            and leave an unconstrained fallback:")]

check("enable_if_and_tags_absent", _enable_if_and_tags_absent, paths = C_SOURCES,
      patterns = {"selector": r"(^|[^A-Za-z0-9_])enable_if(_t)?([^A-Za-z0-9_]|$)|(^|[^A-Za-z0-9_])(struct|class)\s+[A-Za-z0-9_]*_tag(_t)?\s*(\{|;)|" +
                              r"[(,]\s*(std::)?([A-Za-z_][A-Za-z0-9_:]*_tag_t|true_type|false_type)\s*(const\s*)?&?\s*[,)]"})
example(rejects = "enable_if_and_tags_absent", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""template <typename value_type_, typename = std::enable_if_t<std::is_integral_v<value_type_>>>
inline value_type_ probe(value_type_ value) noexcept { return value; }
"""))
example(rejects = "enable_if_and_tags_absent", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""struct sorted_tag_t {};
inline int probe(int value, sorted_tag_t) noexcept { return value; }
"""))
example(rejects = "enable_if_and_tags_absent", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline int probe(int value, std::true_type) noexcept { return value; }
"""))
example(accepts = "enable_if_and_tags_absent", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""template <typename value_type_>
inline int probe(value_type_ value) noexcept requires std::is_integral_v<value_type_> {
    return static_cast<int>(value);
}
template <typename value_type_>
inline int probe(value_type_) noexcept {
    return 0;
}
using probe_category_t = std::random_access_iterator_tag;
"""))

def _pointer_references(c):
    code = c.lines(view = "code")
    bound = [line for line in blank(["+" + code[number - 1] for number in c.added() if number <= len(code)], "literals")
             if re.search(r"[A-Za-z0-9_>]\s*\*+\s*(const\s*)?&\s*[A-Za-z_]", line) and "&&" not in line]
    if not bound:
        return []
    return [c.deny(bound, "%s takes or binds a reference to a pointer; return the outputs, pass a view or a struct, or name\n" % c.path() +
                          "            the slot by index:")]

check("pointer_references", _pointer_references, paths = C_SOURCES, patterns = {"reference": r"\*\s*(const\s*)?&"})
example(rejects = "pointer_references", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""inline void probe(char **&arguments) noexcept { arguments = nullptr; }
"""))
example(rejects = "pointer_references", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""inline void probe(char const*& cursor, std::size_t count) noexcept { cursor += count; }
"""))
example(accepts = "pointer_references", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""/** Advances @p remaining past @p count bytes, never a <tt>char const*& cursor</tt>. */
inline void probe(std::span<char const>& remaining, std::size_t count) noexcept { remaining = remaining.subspan(count); }
"""))

def _aliases_below_includes(c):
    last = 0
    early = []
    for number, line in enumerate(blank(c.lines(view = "code"), "comments"), 1):
        if re.match(r"\s*#\s*include\s*[<\"]", line):
            last = number
        if c.is_added(number) and re.match(r"(namespace\s+[A-Za-z_][A-Za-z0-9_]*\s*=|using\s+namespace\s|using\s+[A-Za-z_][A-Za-z0-9_]*\s*=)", line):
            early.append([number, line])
    early = ["line %d: %s" % (entry[0], entry[1]) for entry in early if entry[0] < last]
    if not early:
        return []
    return [c.deny(early, "%s declares an alias above its last #include; move it below the includes, so no header reads it:" % c.path())]

check("aliases_below_includes", _aliases_below_includes, paths = C_SOURCES, patterns = {"alias": "namespace|using"})
example(rejects = "aliases_below_includes", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""using probe_t = int;
#include <cstddef> // `std::size_t`
inline std::size_t probe(probe_t value) noexcept { return static_cast<std::size_t>(value); }
"""))
example(accepts = "aliases_below_includes", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""#include <cstddef> // `std::size_t`
using probe_t = int;
inline std::size_t probe(probe_t value) noexcept { return static_cast<std::size_t>(value); }
"""))

# The `::types` container headers of each sibling, the only sibling `.hpp` headers a file under `include/` includes.
SIBLING_INCLUDE_HEADERS = ("numkong/(types|memory|vector|tensor|matrix|packed)|stringzilla/(types|string|strings|sets)|" +
                           "forkunion/(types|allocators|atomics|capabilities|distributed|flat|locks|logging|topology)|smashtable/[a-z_]+")

def _umbrella_mix_absent(c):
    libraries = "^(" + "|".join([_setting_text(c, "project_include_prefix")] + c.setting("sibling_projects")) + ")$"
    siblings = "^(" + "|".join(c.setting("sibling_projects")) + ")$"
    containers = "^(" + SIBLING_INCLUDE_HEADERS + r")\.hpp$"
    file = c.path()
    native = {}
    sdk = {}
    mixed = []
    for number, line in enumerate(c.lines(view = "code"), 1):
        if not re.match(r"\s*#\s*include\s*[<\"]", line):
            continue
        quoted = re.search(r"include\s*\"", line) != None
        header = re.sub(r"[>\"].*$", "", re.sub(r"^[^<\"]*[<\"]", "", line, 1), 1)
        if not header.endswith(".hpp"):
            continue
        library = header[:-len(".hpp")]
        parts = library.split("/")
        if re.search(libraries, library):
            native[library] = [number, line]
        elif len(parts) == 2 and parts[0] == parts[1] and re.search(libraries, parts[0]):
            sdk[parts[0]] = [number, line]
        if not file.startswith("include/") or not c.is_added(number):
            continue
        owner = re.sub("/.*$", "", header, 1)
        if owner != header and re.search(siblings, owner):
            if not re.search(containers, header):
                mixed.append("line %d: %s" % (number, line))
            continue
        beside = _resolved_beside(file, header)
        if quoted and c.read("index", beside) != None:
            if beside.startswith("cpp/"):
                mixed.append("line %d: %s" % (number, line))
        elif c.read("index", "include/" + header) == None and c.read("index", "c/" + header) == None and \
             c.read("index", "cpp/" + header) != None:
            mixed.append("line %d: %s" % (number, line))
    for library, umbrella in sdk.items():
        if library in native and (c.is_added(umbrella[0]) or c.is_added(native[library][0])):
            mixed.append("line %d: %s" % (native[library][0], native[library][1]))
            mixed.append("line %d: %s" % (umbrella[0], umbrella[1]))
    if not mixed:
        return []
    return [c.deny(mixed, "%s mixes a library's SDK umbrella with its native one, or reaches from include/ into cpp/\n" % c.path() +
                          "            or past a sibling's ::types headers; include either <X/X.hpp> or <X.hpp>, and keep include/ on\n" +
                          "            include/, the C headers and sibling_include_headers:")]

check("umbrella_mix_absent", _umbrella_mix_absent, paths = C_SOURCES)
example(rejects = "umbrella_mix_absent", path = "bench/probe.cpp", text = source_file("bench/probe.cpp", r"""#include <@sibling_projects@.hpp>
#include <@sibling_projects@/@sibling_projects@.hpp>
"""))
example(accepts = "umbrella_mix_absent", path = "bench/probe.cpp", text = source_file("bench/probe.cpp", r"""#include <@sibling_projects@/@sibling_projects@.h>
#include <@sibling_projects@.hpp>
"""))
example(accepts = "umbrella_mix_absent", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""#include <@sibling_projects@/types.hpp>
"""))
example(rejects = "umbrella_mix_absent", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""#include <@sibling_projects@/@sibling_projects@.hpp>
"""))
example(rejects = "umbrella_mix_absent", path = "include/@project_include_prefix@/probe.hpp",
        text = source_file("include/@project_include_prefix@/probe.hpp", "#include \"@project_include_prefix@/probe_sdk.hpp\"\n"),
        files = {"cpp/@project_include_prefix@/probe_sdk.hpp": source_file("cpp/@project_include_prefix@/probe_sdk.hpp", "inline int probe_sdk() noexcept { return 0; }\n")})
example(accepts = "umbrella_mix_absent", path = "include/@project_include_prefix@/probe.hpp",
        text = source_file("include/@project_include_prefix@/probe.hpp", "#include \"@project_include_prefix@/probe_engine.hpp\"\n"),
        files = {"include/@project_include_prefix@/probe_engine.hpp":
                 source_file("include/@project_include_prefix@/probe_engine.hpp", "inline int probe_engine() noexcept { return 0; }\n")})

# The headers that declare CPU intrinsics.
INTRINSICS_INCLUDE = r"#\s*include\s*<([a-z]*mmintrin|x86intrin|intrin|arm_[a-z0-9]+|riscv_vector|wasm_simd128|altivec)\.h>"
SERIAL_NAME = r"(^|[^A-Za-z0-9_])[A-Za-z0-9_]*_serial_?([^A-Za-z0-9_]|$)"

def _added_kernel_includes(c):
    """Each added `#include` of a kernel header: this project's own outside `c/` and `types_header_paths`, or any nested one."""
    owner = _setting_text(c, "project_include_prefix")
    libraries = "^(" + "|".join([owner] + c.setting("sibling_projects")) + ")$"
    types = "|".join([pattern.replace(".", r"\.").replace("*", "[^/]*") for pattern in c.setting("types_header_paths")])
    kernels = []
    for number, line in enumerate(c.lines(view = "code"), 1):
        if not c.is_added(number) or not re.match(r"\s*#\s*include\s*[<\"]", line):
            continue
        header = re.sub(r"[>\"].*$", "", re.sub(r"^[^<\"]*[<\"]", "", line, 1), 1)
        parts = header.split("/")
        if not re.search(r"\.(h|cuh|metal)$", header) or len(parts) < 2 or not re.search(libraries, parts[0]):
            continue
        if len(parts) > 2 or (parts[0] == owner and (types == "" or not re.search("^(" + types + ")$", "include/" + header)) and
                              c.read("index", "c/" + header) == None):
            kernels.append("line %d: %s" % (number, line))
    return kernels

def _exported_function_names(t):
    """The functions this project's `c/` headers export, those declared with `<P>_API` or `<P>_EXPORT`."""
    names = {}
    for found in t.grep("index", r"^\s*[A-Z][A-Z0-9_]*_(API|EXPORT)\s", ["c/*.h"]):
        name = re.match(r"[^(]*[^A-Za-z0-9_]([A-Za-z_][A-Za-z0-9_]*)\s*\(.*", found[2])
        if name:
            names[name.group(1)] = True
    return names

fact("exported_function_names", _exported_function_names)

def _types_headers_lean(c):
    if not any([_shell_glob_matches(c.path(), pattern) for pattern in c.setting("types_header_paths")]):
        return []
    code = c.lines(view = "code")
    added = ["+" + code[number - 1] for number in c.added() if number <= len(code)]
    exported = c.fact("exported_function_names")
    leaks = _added_kernel_includes(c)
    leaks += [line for line in added if re.search(INTRINSICS_INCLUDE + "|HEADER_ONLY", line)]
    leaks += [line for line in added if any([word in exported for word in re.findall("[A-Za-z_][A-Za-z0-9_]*", line)])]
    if not leaks:
        return []
    return [c.deny(leaks, "%s is a ::types header calling an exported function, including a kernel or intrinsics header,\n" % c.path() +
                          "            or testing HEADER_ONLY; keep containers on the C ABI and move the operation into a cpp/ verb:")]

check("types_headers_lean", _types_headers_lean)
C_ABI = """typedef float nk_f32_t;
@macro_prefix@_API double probe_best(nk_f32_t value);
"""
example(rejects = "types_headers_lean", path = "include/@project_include_prefix@/probe.hpp",
        text = source_file("include/@project_include_prefix@/probe.hpp", "#include \"@project_include_prefix@/probe/serial.h\"\n"),
        settings = {"types_header_paths": ["include/*/probe.hpp"]})
example(accepts = "types_headers_lean", path = "include/@project_include_prefix@/probe.hpp",
        text = source_file("include/@project_include_prefix@/probe.hpp", "#include \"@project_include_prefix@/probe.h\"\n\n\n/** Widens the C scalar inline, never through probe_best(value), which a cpp/ verb wraps. */\n" +
                    "inline double probe(nk_f32_t value) noexcept { return nk_probe_widen_(value); }\n"), settings = {"types_header_paths": ["include/*/probe.hpp"]},
        files = {"c/@project_include_prefix@/probe.h": source_file("c/@project_include_prefix@/probe.h", C_ABI + "static inline double nk_probe_widen_(nk_f32_t value) { return value; }\n")})
example(rejects = "types_headers_lean", path = "include/@project_include_prefix@/probe.hpp",
        text = source_file("include/@project_include_prefix@/probe.hpp", "#include \"@project_include_prefix@/probe.h\"\n\n/** Widens the C scalar through the library. */\n" +
                    "inline double probe(nk_f32_t value) noexcept { return probe_best(value); }\n"), settings = {"types_header_paths": ["include/*/probe.hpp"]},
        files = {"c/@project_include_prefix@/probe.h": source_file("c/@project_include_prefix@/probe.h", C_ABI)})

def _sdk_verbs_dispatch_only(c):
    leaks = _added_kernel_includes(c)
    held = ""
    for number, line in enumerate(c.lines(view = "code"), 1):
        if held != "":
            if not re.match(r"\s*#\s*error", line):
                leaks.append(held)
            held = ""
        if not c.is_added(number):
            continue
        unnamed = re.sub(r"[a-z0-9]+_cap_[a-z0-9_]+_k([^A-Za-z0-9_]|$)", " ", line)
        if re.search(r"(^|[^A-Za-z0-9_])[A-Za-z0-9_]*_serial([^A-Za-z0-9]|$)", unnamed):
            leaks.append("line %d: %s" % (number, line))
        elif "HEADER_ONLY" in line:
            if re.match(r"\s*#\s*if", line):
                held = "line %d: %s" % (number, line)
            else:
                leaks.append("line %d: %s" % (number, line))
    if held != "":
        leaks.append(held)
    if not leaks:
        return []
    return [c.deny(leaks, "%s is a cpp/ SDK header naming a serial kernel, including a kernel header, or testing HEADER_ONLY\n" % c.path() +
                          "            beyond its #error; call the _best export and include only c/ and ::types headers:")]

check("sdk_verbs_dispatch_only", _sdk_verbs_dispatch_only, paths = ["cpp/*/*.h", "cpp/*/*.hpp"])
example(rejects = "sdk_verbs_dispatch_only", path = "cpp/@project_include_prefix@/probe.hpp", text = source_file("cpp/@project_include_prefix@/probe.hpp", r"""inline int probe(int value) noexcept { return probe_serial(value); }
"""))
example(accepts = "sdk_verbs_dispatch_only", path = "cpp/@project_include_prefix@/probe.hpp", text = source_file("cpp/@project_include_prefix@/probe.hpp", """#include "@project_include_prefix@/probe.h"

#if @macro_prefix@_HEADER_ONLY
#error "The SDK links the library; link the cpp target, not the header target"
#endif

/** Dispatches through the library, never through nk_probe_serial(value). */
inline int probe(int value) noexcept { return nk_probe_best(value); }

/** Names the capability floor, a constant rather than a serial kernel. */
inline unsigned probe_floor() noexcept { return sz_cap_serial_k; }
"""),
        files = {"c/@project_include_prefix@/probe.h": source_file("c/@project_include_prefix@/probe.h", "int nk_probe_best(int value);\n")})

def _bindings_avoid_serial(c):
    code = c.lines(view = "code")
    if any([c.path().endswith(pattern[1:]) for pattern in C_COMMENTED]):
        serial_names = ["+" + code[line - 1] for line in added_hit_lines(c, ["serial"]) if re.search(SERIAL_NAME, code[line - 1])]
    else:
        serial_names = ["+" + code[line - 1] for line in added_hit_lines(c, ["serial"])
                        if not re.match(r"\s*(#|//|/\*|\*)", code[line - 1]) and re.search(SERIAL_NAME, code[line - 1])]
    if not serial_names:
        return []
    return [c.deny(serial_names, "%s names a serial kernel in a binding; call the dispatched _best export:" % c.path())]

check("bindings_avoid_serial", _bindings_avoid_serial,
      paths = within(["python", "rust", "javascript", "swift", "golang", "java", "csharp", "mojo", "zig", "wolfram"], [""]),
      exclude = ["*.md", "*.txt", "*.toml", "*.json", "*.yml", "*.yaml"], patterns = {"serial": "_serial"})
example(rejects = "bindings_avoid_serial", path = "python/probe.c", text = source_file("python/probe.c", r"""static int probe(int value) { return nk_probe_serial(value); }
"""))
example(accepts = "bindings_avoid_serial", path = "python/probe.py", text = source_file("python/probe.py", "import probe_native\n\n\ndef probe(value: int) -> int:\n    \"\"\"Calls the dispatched kernel.\"\"\"\n    # Never nk_probe_serial, which only the library's tests reach.\n    return probe_native.nk_probe_best(value)\n"))

def _header_paths_in_one_root(c):
    first, _, relative = c.path().partition("/")
    twins = ""
    for root in ["c", "include", "cpp"]:
        if root != first and c.read("index", root + "/" + relative) != None:
            twins += " " + root + "/" + relative
    if twins == "":
        return []
    return [c.deny([c.path() + twins],
                   "%s shares its path below the root with another of c/, include/ and cpp/; keep each header path in one root:" % c.path())]

check("header_paths_in_one_root", _header_paths_in_one_root,
      paths = ["c/*.h", "c/*.hpp", "include/*.h", "include/*.hpp", "include/*.cuh", "cpp/*.h", "cpp/*.hpp"])
example(rejects = "header_paths_in_one_root", path = "include/@project_include_prefix@/probe.hpp",
        text = source_file("include/@project_include_prefix@/probe.hpp", "inline int probe() noexcept { return 0; }\n"),
        files = {"cpp/@project_include_prefix@/probe.hpp": source_file("cpp/@project_include_prefix@/probe.hpp", "inline int probe_verb() noexcept { return 0; }\n")})
example(accepts = "header_paths_in_one_root", path = "include/@project_include_prefix@/probe.hpp",
        text = source_file("include/@project_include_prefix@/probe.hpp", "inline int probe() noexcept { return 0; }\n"),
        files = {"c/@project_include_prefix@/probe.h": source_file("c/@project_include_prefix@/probe.h", "int probe_abi(void);\n")})

# endregion Shared Gates

# region Pointers and Types

# A public C header's handle names its own incomplete record type, so the compiler refuses one handle passed for another.
check("handles_are_opaque_structs", paths = ["c/*.h"], view = "code",
      patterns = {"untyped": r"^\s*typedef\s+(const\s+)?void(\s+const)?\s*\*\s*(const\s+)?[A-Za-z_][A-Za-z0-9_]*\s*;"},
      message = "{path} declares a handle as `void *`, which converts silently into every other handle;\n" +
                "            write `typedef struct probe_queue_handle_t *probe_queue_t;`, a record type of its own left incomplete:")
example(rejects = "handles_are_opaque_structs", path = "c/@project_include_prefix@/probe.h", text = source_file("c/@project_include_prefix@/probe.h", r"""/** A queue of tasks. */
typedef void *probe_queue_t;
"""))
example(rejects = "handles_are_opaque_structs", path = "c/@project_include_prefix@/probe.h", text = source_file("c/@project_include_prefix@/probe.h", r"""/** A queue of tasks, read only. */
typedef void const *probe_queue_t;
"""))
example(accepts = "handles_are_opaque_structs", path = "c/@project_include_prefix@/probe.h", text = source_file("c/@project_include_prefix@/probe.h", r"""/** A queue of tasks. */
typedef struct probe_queue_handle_t *probe_queue_t;

/** A task the queue runs, with the context its caller passed. */
typedef void (*probe_task_t)(void *context, unsigned long task);
"""))
example(accepts = "handles_are_opaque_structs", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** The address the kernels below write through. */
typedef void *probe_address_t;
"""))

# Members a record keeps to second-guess its caller, judged in every header, and the record types handles point at.
POINTER_TAG_MEMBERS = r"head|magic|tag"
DEVICE_TAG_MEMBERS = r"capabilities|vendor"
RECORD_MEMBER = r"^\s*[A-Za-z_][^;(){}=]*[\s*]([A-Za-z_][A-Za-z0-9_]*)\s*(\[[^]]*\])?\s*(=[^;]*|\{[^}]*\})?\s*;\s*$"
RECORD_OPENER = (r"^\s*(template\s*<[^{]*>\s*)?(typedef\s+)?(struct|union|class)\b\s*([A-Za-z_][A-Za-z0-9_]*)?(\s*<[^{]*>)?" +
                 r"(\s+final)?\s*(:[^{]*)?\{")

def _handle_record_names(t):
    """The record types the public C headers' handles point at, as `typedef struct probe_queue_handle_t *probe_queue_t;` names."""
    names = {}
    for found in t.grep("index", r"^\s*typedef\s+struct\s+[A-Za-z_][A-Za-z0-9_]*\s*\*\s*[A-Za-z_][A-Za-z0-9_]*\s*;", ["c/*.h"]):
        names[re.sub(r"^\s*typedef\s+struct\s+([A-Za-z_][A-Za-z0-9_]*).*$", r"\1", found[2])] = True
    return names

fact("handle_record_names", _handle_record_names)

def _handle_records_carry_no_tags(c):
    """Each added member named as a validation tag: `head`, `magic` or `tag` in any record, and `capabilities` or
    `vendor` in a record a handle points at, which a handle typedef or `handle_record_patterns` names."""
    handles = c.fact("handle_record_names")
    patterns = "|".join(c.setting("handle_record_patterns"))
    offenders = []
    opened = []
    depth = 0
    for number, line in enumerate(c.lines(view = "code"), 1):
        opener = re.match(RECORD_OPENER, line)
        if opener:
            opened.append([opener.group(4) or "", depth + 1, []])
        elif opened and depth == opened[-1][1] and c.is_added(number):
            member = re.match(RECORD_MEMBER, line)
            if member:
                opened[-1][2].append([number, member.group(1), line])
        depth += len(re.findall(r"\{", line)) - len(re.findall(r"\}", line))
        for _ in range(len(opened)):
            if depth >= opened[-1][1]:
                break
            name, _, members = opened.pop()
            closer = re.match(r"^\s*\}\s*([A-Za-z_][A-Za-z0-9_]*)?\s*;", line)
            names = [name, closer.group(1) or ""] if closer else [name]
            handled = [True for each in names if each and (each in handles or (patterns and re.match("^(" + patterns + ")$", each)))]
            for member in members:
                if re.match("^(" + POINTER_TAG_MEMBERS + ")$", member[1]) or (handled and re.match("^(" + DEVICE_TAG_MEMBERS + ")$", member[1])):
                    offenders.append("line %d: %s" % (member[0], member[2]))
            if not opened:
                break
    if not offenders:
        return []
    return [c.deny(offenders, "%s gives a record a member that validates its caller; C trusts the pointer it is given,\n" % c.path() +
                             "            and the SDK's types keep handles apart, so drop the tag and say in the docs what misuse is undefined:")]

check("handle_records_carry_no_tags", _handle_records_carry_no_tags, paths = ["c/*.h", "include/*.h", "include/*.hpp", "include/*.cuh", "src/*.h", "src/*.hpp", "src/*.cuh"], view = "code")
example(rejects = "handle_records_carry_no_tags", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** A queue of tasks. */
struct probe_queue_handle_t {

    /** Marks a live queue. */
    unsigned magic;

    /** The tasks it holds. */
    unsigned long tasks;
};
"""))
example(rejects = "handle_records_carry_no_tags", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** A stream on one device. */
struct probe_stream_handle_t {

    /** The capabilities of its device. */
    unsigned long long capabilities;

    /** The queue it orders work on. */
    void *queue;
};
"""), files = {"c/@project_include_prefix@/probe_types.h": source_file("c/@project_include_prefix@/probe_types.h", r"""/** A stream on one device. */
typedef struct probe_stream_handle_t *probe_stream_t;
""")})
example(rejects = "handle_records_carry_no_tags", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** A CUDA stream record. */
typedef struct {

    /** The vendor that made it. */
    int vendor;

    /** The queue it orders work on. */
    void *queue;
} probe_stream_cuda_t_;
"""), settings = {"handle_record_patterns": ["probe_stream_[a-z]+_t_"]})
example(accepts = "handle_records_carry_no_tags", path = "c/@project_include_prefix@/probe.h", text = source_file("c/@project_include_prefix@/probe.h", r"""/** What a caller asks of a search. */
typedef struct probe_options_t {

    /** The capabilities the search may use. */
    unsigned long long capabilities;

    /** The vendor whose devices it may use. */
    int vendor;
} probe_options_t;
"""))
example(rejects = "handle_records_carry_no_tags", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""/** Queues of one task type. */
template <typename task_type_>
struct probe_queue {

    /** Marks a live queue. */
    unsigned magic {};
};

/** Queues of plain indices. */
template <>
struct probe_queue<unsigned> {

    /** Marks the queue's kind. */
    unsigned tag = 0;
};
"""))
example(accepts = "handle_records_carry_no_tags", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""/** A queue of tasks. */
struct probe_queue_t_ {

    /** The tasks it holds. */
    unsigned long tasks;

    /** The first of its tasks. */
    unsigned long first() const noexcept {
        unsigned long head = tasks;
        return head;
    }
};
"""))

# Pointer conversions a change adds outside the helpers that own them: a `reinterpret_cast`, or a C cast to a pointer type.
# A view as bytes, `void`, `char`, `unsigned char` or `std::byte`, aliases anything, so neither warns about it.
REINTERPRET_CAST = r"reinterpret_cast\s*<((?:[^<>]|<[^<>]*>)*)>"
C_POINTER_CAST = (r"(?:^|[^A-Za-z0-9_\s]|[^A-Za-z0-9_](?:return|case))\s*\(\s*((?:const\s+|volatile\s+|struct\s+|unsigned\s+|signed\s+)*" +
                  r"[A-Za-z_][A-Za-z0-9_:]*(?:\s+const)?(?:\s*\*+\s*(?:const\s*)?)+)\)\s*[A-Za-z_(&*]")
BYTE_POINTER = r"^\s*(const\s+|volatile\s+)*(unsigned\s+|signed\s+)?(void|char|std::byte)(\s+const|\s+volatile)*\s*\*\s*(const\s*)?$"

def _converts_pointers(line):
    """Whether `line` casts to a pointer type other than a view as bytes."""
    targets = re.findall(REINTERPRET_CAST, line) + re.findall(C_POINTER_CAST, line)
    return [True for target in targets if not re.match(BYTE_POINTER, target)] != []

def _pointer_casts_through_views(c):
    """Warns at each added pointer cast outside a function `pointer_view_helpers` names, which a reader checks by hand."""
    helpers = "|".join(c.setting("pointer_view_helpers"))
    casts = []
    inside = False
    for number, line in enumerate(c.lines(view = "code"), 1):
        if helpers and re.match(r"^[A-Za-z_].*[\s*&](" + helpers + r")\s*\(", line) and not re.search(r";\s*$", line):
            inside = not re.search(r"\}\s*$", line)
            continue
        if inside:
            inside = not re.match(r"^\}", line)
            continue
        if c.is_added(number) and _converts_pointers(line) and not re.search(r"(sizeof|alignof|decltype|_Alignof)\s*\(\s*\(?[^()]*\*\s*\)", line):
            casts.append("line %d: %s" % (number, line.strip()))
    if casts:
        print("%s converts pointers outside its typed views and byte helpers; check each by hand, or call a helper:\n            %s" %
              (c.path(), "\n            ".join(casts)))
    return []

check("pointer_casts_through_views", _pointer_casts_through_views, paths = C_SOURCES, view = "code")
example(warns = "pointer_casts_through_views", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""static unsigned probe_first(void const *bytes) { return *(unsigned const *)bytes; }
"""))
example(warns = "pointer_casts_through_views", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline unsigned probe_first(void const *bytes) noexcept { return *reinterpret_cast<unsigned const *>(bytes); }
"""))
example(warns = "pointer_casts_through_views", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline std::span<int> *probe_first(std::byte *bytes) noexcept { return reinterpret_cast<std::span<int> *>(bytes); }
"""))
example(accepts = "pointer_casts_through_views", path = "include/@project_include_prefix@/probe.h", text = source_file("include/@project_include_prefix@/probe.h", r"""/** The record behind a queue handle. */
static struct probe_queue_t_ *probe_queue_record_(probe_queue_t queue) {
    return (struct probe_queue_t_ *)queue;
}

static unsigned long probe_tasks(probe_queue_t queue) { return probe_queue_record_(queue)->tasks * sizeof(int *) + (unsigned long)(2 * 3); }
"""), settings = {"pointer_view_helpers": ["probe_[a-z_]*record_"]})
example(accepts = "pointer_casts_through_views", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline void const *probe_address(unsigned const *values) noexcept { return reinterpret_cast<void const *>(values); }

inline void *probe_scratch(unsigned *values) noexcept { return (void *)values; }
"""))

def _reason_above(c, line, words):
    """Whether a comment on the four lines above `line` says one of `words`, as a statement may wrap."""
    above = c.lines()[max(0, line - 5):line - 1]
    return [True for text in above if re.match(r"\s*(//|# |/\*|\* )", text) and re.search(words, text)] != []

# A pointer cast to bytes, stepped forward by a sum and cast back, as C or C++ spells the casts. A step backwards, as
# from a member to the record around it, subtracts and passes.
BYTE_POINTEE = r"(?:(?:const|unsigned|device|threadgroup|constant)\s+)*(?:\w+::)*\w*(?:char|byte|byte_t|[ub]8_t|uint8_t)(?:\s+const)?"
BYTE_CAST = r"(?:\(|(?:reinterpret|static)_cast\s*<)\s*(?:" + BYTE_POINTEE + r"\s*\*\s*(?:const\s*)?|sz_c?ptr_t\s*)[>)]"
BYTE_ADDRESS = BYTE_CAST + r"(?:[^;()?-]|->|\((?:[^()]|\([^()]*\))*\))*"
BYTE_STEP = (r"(?:\*\s*(?:const\s*)?\)|_cast\s*<[^;()]*\*\s*(?:const\s*)?>)\s*\(\s*" +
             r"(?:" + BYTE_ADDRESS + r"|\(\s*" + BYTE_ADDRESS + r"\)\s*)\+")

def _byte_steps_through_helper(c):
    """Denies a byte step spelled as two casts, unless a comment above says that its stride may be negative."""
    steps = [hit for hit in c.hits("step") if not _reason_above(c, hit.line, r"(^|[^A-Za-z-])[Nn]egative\b")]
    if not steps:
        return []
    helper = c.setting("project_advance_bytes")
    fix = "%s or %sconst_, or a typed view in C++" % (helper, helper) if helper else "a typed view"
    return [c.deny(steps, "%s casts a pointer to bytes, adds and casts back; step it through %s,\n" % (c.path(), fix) +
                          "            or say in a comment directly above that the stride may be negative:")]

check("byte_steps_through_helper", _byte_steps_through_helper, paths = C_SOURCES, view = "code", patterns = {"step": BYTE_STEP})
example(rejects = "byte_steps_through_helper", path = "python/probe.c", text = source_file("python/probe.c", r"""static float *probe_row(float *rows, size_t row, size_t stride) {
    return (float *)((char *)rows + row * stride);
}
"""))
example(rejects = "byte_steps_through_helper", path = "python/probe.c", text = source_file("python/probe.c", r"""static float *probe_row(float *rows, size_t row, size_t stride) {
    return (float *)(((char *)rows) + row * stride);
}
"""))
example(accepts = "byte_steps_through_helper", path = "python/probe.c", text = source_file("python/probe.c", r"""static float *probe_next(float *rows, float *spare, size_t row) {
    return (float *)((char *)rows != NULL ? rows : spare + row);
}
"""))
example(accepts = "byte_steps_through_helper", path = "python/probe.c", text = source_file("python/probe.c", r"""static float *probe_next(char *rows, size_t row) { return (float *)((char *)rows) + row; }
"""))
example(rejects = "byte_steps_through_helper", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""inline float const *probe_row(void const *rows, std::size_t row, std::size_t stride) noexcept {
    return reinterpret_cast<float const *>(static_cast<std::byte const *>(rows) + row * stride);
}
"""))
example(accepts = "byte_steps_through_helper", path = "python/probe.c", text = source_file("python/probe.c", r"""static float *probe_row(float *rows, size_t row, size_t stride) {
    return (float *)@project_advance_bytes@(rows, row * stride);
}
"""))
example(accepts = "byte_steps_through_helper", path = "python/probe.c", text = source_file("python/probe.c", r"""static float *probe_row(float *rows, ptrdiff_t row, ptrdiff_t stride) {
    // NumPy's strides may be negative
    return (float *)((char *)rows + row * stride);
}
"""))
example(accepts = "byte_steps_through_helper", path = "python/probe.c", text = source_file("python/probe.c", r"""static probe_task_t *probe_task_of(void *call) {
    return (probe_task_t *)((char *)call - offsetof(probe_task_t, call));
}
"""))

# A compare-exchange in any language, as `compare_exchange_weak`, `compareAndSet`, `CompareExchange`, `cmpxchgWeak` or
# `atomicCAS`, and the single read-modify-writes a comment names to say why none of them does.
COMPARE_EXCHANGE = r"(?i)(?:compare_?(?:exchange|and_?(?:exchange|swap|set))\w*|cmpxchg\w*|atomic_?cas)\s*(?:<[^<>()]*>\s*)?\("
READ_MODIFY_WRITE = r"(^|[^A-Za-z_-])([Ee]xchange|[Ss]wap|fetch_[a-z]+|atomic[A-Z][a-z]+|read-modify-write)\b"

def _compare_exchanges_say_why(c):
    """Denies a compare-exchange unless a comment above names the single read-modify-write that can't replace it."""
    unexplained = [hit for hit in c.hits("exchange") if not c.has("comment", hit.line) and
                   re.search(COMPARE_EXCHANGE, re.sub(r'"[^"]*"|//.*|# .*', "", c.lines()[hit.line - 1])) and
                   not _reason_above(c, hit.line, READ_MODIFY_WRITE)]
    if not unexplained:
        return []
    return [c.deny(unexplained, "%s adds a compare-exchange, which retries under contention; let the old value that one exchange,\n" % c.path() +
                                "            fetch_add or fetch_or returns pick the winner, or say in a comment directly above why it can't, as\n" +
                                "            `// A plain exchange would publish the chain before its last link points at what was below.`:")]

# Tests race a word on purpose, and a model repeats a library line that already says why.
check("compare_exchanges_say_why", _compare_exchanges_say_why, paths = C_SOURCES + BINDING_SOURCES + ["*.java", "*.cs"],
      exclude = ["*[Tt]est*", "verification/*"], view = "code", unless = ["comment"],
      patterns = {"exchange": COMPARE_EXCHANGE, "comment": r"^\s*(//|/\*|\*\s|# )"})
example(rejects = "compare_exchanges_say_why", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""bool probe_claim(fu::standard_atomic_ref<unsigned> claimed) noexcept {
    // Only one caller may grow the table
    unsigned idle = 0;
    return claimed.compare_exchange_strong(idle, 1, std::memory_order_acquire, std::memory_order_relaxed);
}
"""))
example(rejects = "compare_exchanges_say_why", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""fn probe_claim(claimed: &AtomicU32) -> bool {
    claimed.compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed).is_ok()
}
"""))
example(rejects = "compare_exchanges_say_why", path = "golang/probe.go", text = source_file("golang/probe.go", r"""func probeClaim(claimed *atomic.Uint32) bool { return claimed.CompareAndSwap(0, 1) }
"""))
example(rejects = "compare_exchanges_say_why", path = "swift/Probe.swift", text = source_file("swift/Probe.swift", r"""func probeClaim(_ claimed: Atomic<UInt32>) -> Bool {
    claimed.compareExchange(expected: 0, desired: 1, ordering: .acquiring).exchanged
}
"""))
example(accepts = "compare_exchanges_say_why", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""void probe_push(fu::standard_atomic_ref<record_t *> top, record_t &newest, record_t &oldest) noexcept {
    record_t *observed = top.load(std::memory_order_relaxed);
    // A plain exchange would publish the chain before its last link points at what was below
    do oldest.next = observed;
    while (!top.compare_exchange_weak(observed, &newest, std::memory_order_release, std::memory_order_relaxed));
}
"""))
example(rejects = "compare_exchanges_say_why", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""void probe_raise(fu::standard_atomic_ref<unsigned> word, unsigned bits) noexcept {
    unsigned observed = word.load(std::memory_order_relaxed), desired;
    do desired = observed | bits;
    while (!word.compare_exchange_weak(observed, desired));
}
"""))
example(accepts = "compare_exchanges_say_why", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""fn probe_count(count: &AtomicU32) -> u32 {
    count.fetch_add(1, Ordering::Relaxed) // Unlike compare_exchange(), never retries
}
"""))
example(accepts = "compare_exchanges_say_why", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""bool probe_exchange(fu::standard_atomic_ref<unsigned> word, unsigned &expected, unsigned desired) noexcept {
    /* The caller picked this over a plain exchange */
    return word.compare_exchange_strong(expected, desired, std::memory_order_acq_rel, std::memory_order_acquire);
}
"""))
example(accepts = "compare_exchanges_say_why", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""bool probe_claim(fu::standard_atomic_ref<unsigned> claimed, unsigned idle) noexcept {
    return claimed.compare_exchange_strong(idle, 1, std::memory_order_acquire, std::memory_order_relaxed);
}
"""))

# The public C surface a commit adds or changes, which its message names symbol by symbol, so review sees each one.
PUBLIC_DECLARATION_OPENER = r"^\s*([A-Z][A-Z0-9_]*_(API|EXPORT)\s|typedef\s|(typedef\s+)?(struct|union|enum)\s+[A-Za-z_][A-Za-z0-9_]*\s*\{|(typedef\s+)?enum\s*\{)"

def _public_declarations(text):
    """Each declaration of one header as `{normalized text: name}`: `*_API` functions, typedefs, record types, and the
    constants inside enum bodies, a multi-line declaration joined up to its `;` or `{`."""
    found = {}
    lines = blank((text or "").split("\n"), "comments")
    statement = ""
    in_enum = False
    for line in lines:
        code = line.strip()
        if not code or code.startswith("#"):
            continue
        if in_enum:
            if code.startswith("}"):
                in_enum = False
            else:
                constant = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(=[^,]*)?,?$", code)
                if constant:
                    found["enum " + " ".join(code.rstrip(",").split())] = constant.group(1)
        if not statement and not re.match(PUBLIC_DECLARATION_OPENER, line):
            continue
        statement = (statement + " " + code).strip()
        if not re.search(r"[;{]\s*$", code):
            continue
        normalized = " ".join(statement.split())
        statement = ""
        record = re.match(r"^(typedef\s+)?(struct|union|enum)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{", normalized)
        if record:
            found[normalized] = record.group(3)
        elif re.match(r"^(typedef\s+)?enum\s*\{", normalized):
            pass
        elif normalized.startswith("typedef"):
            name = re.search(r"\(\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*\(", normalized) or re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*(\[[^]]*\])?\s*;$", normalized)
            if name:
                found[normalized] = name.group(1)
        else:
            name = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", normalized)
            if name:
                found[normalized] = name.group(1)
        inline = re.search(r"\benum\b[^{;]*\{([^}]*)\}\s*([A-Za-z_][A-Za-z0-9_]*)?\s*;$", normalized)
        if inline:
            if inline.group(2):
                found[normalized] = inline.group(2)
            for entry in inline.group(1).split(","):
                constant = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(=.*)?$", entry)
                if constant:
                    found["enum " + " ".join(entry.split())] = constant.group(1)
        elif re.search(r"\benum\b[^;]*\{$", normalized):
            in_enum = True
    return found

def _message_names(message):
    """The message with each name family its brace lists spell, as `probe_{count,clear}_{serial,parallel}`, written out
    name by name; a list may wrap after its commas."""
    for family in re.findall(r"[A-Za-z0-9_]*(?:\{[A-Za-z0-9_,\s]+\}[A-Za-z0-9_]*)+", message):
        names = [""]
        for members, literal in re.findall(r"\{([A-Za-z0-9_,\s]+)\}|([A-Za-z0-9_]+)", family):
            options = [member.strip() for member in members.split(",") if member.strip()] if members else [literal]
            names = [name + option for name in names for option in options]
        message += "\n" + " ".join(names)
    return message

def _message_names_public_surface(c):
    """Denies a message that leaves out a public C declaration the commit adds or changes, naming each one missing."""
    message = _message_names("\n".join(message_payload(c)))
    missing = []
    for path in c.changed(c.setting("public_header_paths") or ["c/*.h"]):
        before = _public_declarations(c.read("head", path))
        after = _public_declarations(c.read("index", path))
        names = {}
        for statement, name in after.items():
            if statement not in before:
                names[name] = True
        for name in sorted(names.keys()):
            if not re.search(r"(^|[^A-Za-z0-9_])" + name + r"([^A-Za-z0-9_]|$)", message):
                missing.append("%s: %s" % (path, name))
    if not missing:
        return []
    return [c.deny(None, "the message leaves out %d public C declarations this commit adds or changes; show each as its\n" % len(missing) +
                         "            exact header change, before and after:\n            " + "\n            ".join(missing))]

check("message_names_public_surface", _message_names_public_surface, trigger = "commit")
PUBLIC_SEED = r"""/** Counts the tasks of a queue. */
PROBE_API int probe_count(probe_queue_t queue);
"""
example(rejects = "message_names_public_surface", path = "c/@project_include_prefix@/probe.h",
        head = source_file("c/@project_include_prefix@/probe.h", PUBLIC_SEED),
        text = source_file("c/@project_include_prefix@/probe.h", PUBLIC_SEED + r"""
/** Clears a queue. */
PROBE_API int probe_clear(probe_queue_t queue,
                          int keep);

/** How a queue orders its tasks. */
typedef enum probe_order_t {
    probe_order_fifo_k = 0,
    probe_order_lifo_k = 1,
} probe_order_t;
"""), message = r"""Add: Clear a queue of its tasks

Callers can now empty a queue between rounds.
""")
example(rejects = "message_names_public_surface", path = "c/@project_include_prefix@/probe.h",
        head = source_file("c/@project_include_prefix@/probe.h", PUBLIC_SEED),
        text = source_file("c/@project_include_prefix@/probe.h", PUBLIC_SEED.replace("probe_queue_t queue);", "probe_queue_t queue, int order);")),
        message = r"""Break: Count a queue's tasks in one order

Counting now takes the order to count in.
""")
example(accepts = "message_names_public_surface", path = "c/@project_include_prefix@/probe.h",
        head = source_file("c/@project_include_prefix@/probe.h", PUBLIC_SEED),
        text = source_file("c/@project_include_prefix@/probe.h", PUBLIC_SEED + r"""
/** Clears a queue. */
PROBE_API int probe_clear(probe_queue_t queue,
                          int keep);

/** How a queue orders its tasks. */
typedef enum probe_order_t {
    probe_order_fifo_k = 0,
    probe_order_lifo_k = 1,
} probe_order_t;
"""), message = r"""Add: Clear a queue of its tasks

    // after
    PROBE_API int probe_clear(probe_queue_t queue, int keep);
    typedef enum probe_order_t {
        probe_order_fifo_k = 0,
        probe_order_lifo_k = 1,
    } probe_order_t;
""")
example(accepts = "message_names_public_surface", path = "c/@project_include_prefix@/probe.h",
        head = source_file("c/@project_include_prefix@/probe.h", PUBLIC_SEED),
        text = source_file("c/@project_include_prefix@/probe.h", PUBLIC_SEED + r"""
/** Clears a queue on the serial tier. */
PROBE_API int probe_clear_serial(probe_queue_t queue);

/** Clears a queue on the parallel tier. */
PROBE_API int probe_clear_parallel(probe_queue_t queue);
"""), message = r"""Add: Clear a queue of its tasks on every tier

    // after
    PROBE_API int probe_clear_{serial,
                               parallel}(probe_queue_t queue);
""")
example(accepts = "message_names_public_surface", path = "c/@project_include_prefix@/probe.h",
        head = source_file("c/@project_include_prefix@/probe.h", PUBLIC_SEED),
        text = source_file("c/@project_include_prefix@/probe.h", PUBLIC_SEED + r"""
/** Clears a queue on the serial tier. */
PROBE_API int probe_clear_serial(probe_queue_t queue);

/** Drains a queue on the parallel tier. */
PROBE_API int probe_drain_parallel(probe_queue_t queue);
"""), message = r"""Add: Clear & drain a queue on every tier

    // after
    PROBE_API int probe_{clear, drain}_{serial, parallel}(probe_queue_t queue);
""")
example(rejects = "message_names_public_surface", path = "c/@project_include_prefix@/probe.h",
        head = source_file("c/@project_include_prefix@/probe.h", PUBLIC_SEED),
        text = source_file("c/@project_include_prefix@/probe.h", PUBLIC_SEED + r"""
/** The most tasks a queue holds. */
enum { probe_limit_k = 8 };
"""), message = r"""Add: Cap a queue's tasks

Queues now hold at most a fixed number of tasks.
""")
example(accepts = "message_names_public_surface", path = "c/@project_include_prefix@/probe.h",
        head = source_file("c/@project_include_prefix@/probe.h", PUBLIC_SEED),
        text = source_file("c/@project_include_prefix@/probe.h", PUBLIC_SEED.replace("/** Counts the tasks of a queue. */", "/** Counts the tasks a queue holds. */")),
        message = r"""Docs: Say what a queue's count covers
""")

# C++, CUDA and HIP sources, whose math calls name the `std::` overload; Metal spells its overloads bare, without `std::`.
MATH_SPELLING_SOURCES = ["*.hpp", "*.cpp", "*.cc", "*.cu", "*.cuh", "*.hip"]
MATH_NOTE_OR_DIRECTIVE_LINE = r"^\s*(#|//|/\*|\*( |/|$))"

# The C math library's names, which C++ overloads by type under `std::`.
LIBC_MATH_NAMES = ("sqrt|cbrt|pow|exp|exp2|expm1|log|log2|log10|log1p|sin|cos|tan|asin|acos|atan|atan2|sinh|cosh|tanh|asinh|acosh|atanh|" +
                   "hypot|fabs|fmod|remainder|floor|ceil|trunc|lround|llround|nearbyint|rint|fma|fmin|fmax|fdim|copysign|ldexp|frexp|" +
                   "modf|scalbn|ilogb|logb|erf|erfc|tgamma|lgamma")

# The CUDA and HIP math API's names beyond C's, overloaded by type in C++ and spelled with a suffix in C.
VENDOR_MATH_NAMES = "rsqrt|rcbrt|rhypot|exp10|sincos|sinpi|cospi|sincospi|norm3d|rnorm3d|norm4d|rnorm4d|erfinv|erfcinv|normcdf|normcdfinv"

def _math_spellings(c):
    """Denies bare and typed C math names, outside the C device headers `math_spellings_exempt` names."""
    if [True for pattern in c.setting("math_spellings_exempt") if _shell_glob_matches(c.path(), pattern)]:
        return []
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

check("math_spellings", _math_spellings, paths = MATH_SPELLING_SOURCES, view = "prose", unless = ["note"],
      patterns = {"call": "(" + LIBC_MATH_NAMES + "|" + VENDOR_MATH_NAMES + r")[fl]?\s*\(", "note": MATH_NOTE_OR_DIRECTIVE_LINE})
example(rejects = "math_spellings", path = "include/@project_include_prefix@/probe.hpp",
        text = source_file("include/@project_include_prefix@/probe.hpp", "inline float probe(float value) noexcept { return sqrt(value); }\n"))
example(rejects = "math_spellings", path = "include/@project_include_prefix@/probe.cu",
        text = source_file("include/@project_include_prefix@/probe.cu", "__device__ inline float probe(float value) { return fmaxf(value, 0.0f); }\n"))
example(rejects = "math_spellings", path = "include/@project_include_prefix@/probe.cu",
        text = source_file("include/@project_include_prefix@/probe.cu", "__device__ inline float probe(float value) { return rsqrtf(value); }\n"))
example(rejects = "math_spellings", path = "include/@project_include_prefix@/probe.hpp",
        text = source_file("include/@project_include_prefix@/probe.hpp", "inline float probe(float value) noexcept { return std::sqrtf(value); }\n"))
example(accepts = "math_spellings", path = "include/@project_include_prefix@/probe.hpp",
        text = source_file("include/@project_include_prefix@/probe.hpp", "inline float probe(float value) noexcept { return std::sqrt(value) + kernel.exp(value); }\n"))
example(accepts = "math_spellings", path = "include/@project_include_prefix@/probe.cu",
        text = source_file("include/@project_include_prefix@/probe.cu", "__device__ inline float probe(float value) { return std::fmax(rsqrt(value), 0.0f); }\n"))

# endregion Pointers and Types

# region Failures, Lifetimes and Names

check("swift_throws_typed", paths = ["swift/*.swift"], exclude = BINDING_TESTS, view = "code",
      patterns = {"untyped": r"\bthrows(\s*$|\s+[^\s(]|\s*\{)"},
      message = "{path} throws without a type, which boxes every error on the heap; write `throws(Error)`, in closures too:")
example(rejects = "swift_throws_typed", path = "swift/Probe.swift", text = source_file("swift/Probe.swift", r"""public func probe() throws -> Int { 1 }
"""))
example(accepts = "swift_throws_typed", path = "swift/Probe.swift", text = source_file("swift/Probe.swift", r"""public func probe() throws(Error) -> Int { 1 }
public func borrow<R>(_ body: () throws(Error) -> R) rethrows -> R { try body() }
"""))

check("rust_one_error_type", paths = ["rust/*.rs"], view = "code",
      patterns = {"another": r"\bpub\s+(enum\s+\w*Error|struct\s+\w+Error)\b"},
      message = "{path} declares another error type; return the crate's `Error { status, message }`:")
example(rejects = "rust_one_error_type", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""pub enum ProbeError { Malformed(usize) }
"""))
example(accepts = "rust_one_error_type", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""pub struct Error { pub status: Status, pub message: &'static str }
"""))

# The SDK folders, and the words every one of them spells whole, wherever a name holds them.
SDK_SOURCES = ["golang/*.go", "swift/*.swift", "javascript/*.ts", "java/*.java", "csharp/*.cs", "python/*.pyi", "rust/*.rs", "*.mojo"]
check("acronyms_capitalized", paths = SDK_SOURCES, view = "code",
      patterns = {"humped": r"\b\w*(Cpu|Gpu|Cuda|Vram|Nvme|Ram|Gds|Rocm|Spdk)([A-Z0-9][A-Za-z0-9]*)?([^A-Za-z0-9]|$)" +
                            r"|\b\w*(\wNVMe([^a-z]|$)|NVMe[A-Z0-9_])" +
                            r"|\b(struct|enum|trait|type|union|comptime|class|interface|record|func|fn|case|const)\s+" +
                            r"\w*?(Hip|Sha|Hmac|Aes|Gcm|Utf|Glu|Json|Html|Xml|Wasm|Simd)([A-Z0-9<({:;=\s]|$)"},
      message = "{path} lowercases an acronym inside a name; write CPU, NVME, SHA256 or UTF8 whole, and ROCm by its brand:")
example(rejects = "acronyms_capitalized", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""pub struct CudaStream;
"""))
example(rejects = "acronyms_capitalized", path = "golang/probe.go", text = source_file("golang/probe.go", r"""func ExecutorForRam() {}
"""))
example(rejects = "acronyms_capitalized", path = "javascript/probe.ts", text = source_file("javascript/probe.ts", r"""const executor = Executor.forVram({ devices: [0] });
"""))
example(accepts = "acronyms_capitalized", path = "javascript/probe.ts", text = source_file("javascript/probe.ts", r"""const executor = Executor.forVRAM({ devices: gpuDevices, cpuClassCeiling: "intel-haswell" });
"""))
example(rejects = "acronyms_capitalized", path = "golang/probe.go", text = source_file("golang/probe.go", r"""type NVMeClass int32
"""))
example(accepts = "acronyms_capitalized", path = "python/probe.pyi", text = source_file("python/probe.pyi", r'''path: str
"""A directory on an NVMe drive."""
'''))
example(accepts = "acronyms_capitalized", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""pub struct CUDAStream;
pub struct Shape;
"""))

# What a callback answers reads as a verb on its own, in every product.
CALLBACK_ANSWERS = ["admit_k", "reject_k", "continue_k", "cancel_k"]

def _enumerators_carry_their_type(c):
    """Whether every added enumerator of a public C enum starts with the enum's own name."""
    prefix = c.setting("project_include_prefix") + "_"
    if not c.path().startswith("c/" + c.setting("project_include_prefix") + "/"):
        return []
    strays = []
    name = ""
    for number, line in enumerate(c.lines(view = "code"), 1):
        opened = re.search(r"\btypedef\s+enum\s+(" + prefix + r"\w+)_t\b", line)
        if opened:
            name = opened.group(1)
        found = re.match(r"\s*(" + prefix + r"\w+_k)\b", line) if name else None
        if found and c.is_added(number) and not found.group(1).startswith(name + "_") and not found.group(1)[len(prefix):] in CALLBACK_ANSWERS:
            strays.append("line %d: %s, of %s_t" % (number, found.group(1), name))
        if "}" in line:
            name = ""
    if not strays:
        return []
    return [c.deny(strays, "%s names an enumerator apart from its enum; start it with the enum's name:" % c.path())]

check("enumerators_carry_their_type", _enumerators_carry_their_type, paths = ["c/*.h"], view = "code",
      patterns = {"enum": r"\btypedef\s+enum\b"})
example(rejects = "enumerators_carry_their_type", path = "c/@project_include_prefix@/types.h", text = source_file("c/@project_include_prefix@/types.h", r"""typedef enum @project_include_prefix@_scan_mode_t {
    @project_include_prefix@_scan_ordered_k = 0,
} @project_include_prefix@_scan_mode_t;
"""))
example(accepts = "enumerators_carry_their_type", path = "c/@project_include_prefix@/types.h", text = source_file("c/@project_include_prefix@/types.h", r"""typedef enum @project_include_prefix@_scan_mode_t {
    @project_include_prefix@_scan_mode_ordered_k = 0,
} @project_include_prefix@_scan_mode_t;
typedef enum @project_include_prefix@_admission_t {
    @project_include_prefix@_admit_k = 0,
} @project_include_prefix@_admission_t;
"""))

def _swift_install_resolves(c):
    """Whether the README installs this package by revision while the package itself pins one by revision."""
    if not c.changed(["swift/README.md", "README.md", "Package.swift"]):
        return []
    if not re.search(r"\brevision\s*:", c.read("index", "Package.swift") or ""):
        return []
    versioned = []
    for path in ["swift/README.md", "README.md"]:
        for number, line in enumerate((c.read("index", path) or "").split("\n"), 1):
            if re.search(r"\.package\(\s*url:", line) and not re.search(r"\b(revision|branch)\s*:", line):
                versioned.append("%s:%d: %s" % (path, number, line.strip()))
    if not versioned:
        return []
    return [c.deny(versioned, "SwiftPM resolves no version of a package that pins its own dependency by commit; install by `revision:`:")]

check("swift_install_resolves", _swift_install_resolves, trigger = "tree")
example(rejects = "swift_install_resolves", path = "swift/README.md", text = ".package(url: \"https://github.com/probe/Probe\", from: \"1.0.0\")\n",
        files = {"Package.swift": ".package(url: \"https://github.com/probe/Other\", revision: \"1\")\n"})
example(accepts = "swift_install_resolves", path = "swift/README.md", text = ".package(url: \"https://github.com/probe/Probe\", revision: \"1\")\n",
        files = {"Package.swift": ".package(url: \"https://github.com/probe/Other\", revision: \"1\")\n"})
example(accepts = "swift_install_resolves", path = "swift/README.md", text = ".package(url: \"https://github.com/probe/Probe\", from: \"1.0.0\")\n",
        files = {"Package.swift": "let package = Package(name: \"Probe\")\n"})

check("waits_never_discarded", paths = C_FAMILY, view = "code",
      patterns = {"dropped": r"\[\[maybe_unused\]\]\s+status_t\s+const\s+\w+\s*=.*\bwait\("},
      message = "{path} ignores a failed wait; memory the device may still write must be abandoned:")
example(rejects = "waits_never_discarded", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""inline void probe(stream_t &stream) noexcept { [[maybe_unused]] status_t const waited = stream.wait(); }
"""))
example(accepts = "waits_never_discarded", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""inline bool probe(stream_t &stream) noexcept { return stream.wait() == status_t::success_k; }
"""))

check("sdk_types_drop_the_library_name", paths = SDK_SOURCES, view = "code",
      patterns = {"prefixed": r"\b(class|struct|enum|interface|record|protocol|trait|type|typealias)\s+(NumKong|StringZilla|ForkUnion|SmashTable|USearch|UStore|UForm|UCall)[A-Z]\w*"},
      message = "{path} repeats the library's name in a type; the module already says it, as `usearch.Error` does:")
example(rejects = "sdk_types_drop_the_library_name", path = "swift/Probe.swift", text = source_file("swift/Probe.swift", r"""public enum USearchError: Swift.Error { case probe }
"""))
example(accepts = "sdk_types_drop_the_library_name", path = "swift/Probe.swift", text = source_file("swift/Probe.swift", r"""public enum Error: Swift.Error { case probe }
"""))

check("results_hold_no_options", paths = ["rust/*.rs", "cpp/*.hpp", "golang/*.go", "*.mojo"], view = "code",
      patterns = {"nested": r"\bResult<\s*Option<|\bOption<\s*Result<|\bexpected<\s*(std::)?optional<|,\s*bool,\s*error\)|\braises\b[^:]*->\s*Optional\["},
      message = "{path} nests an absent value inside a result; absence is a status, so answer `not_found`:")
example(rejects = "results_hold_no_options", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""pub fn get(key: u64) -> Result<Option<u64>> { probe(key) }
"""))
example(rejects = "results_hold_no_options", path = "golang/probe.go", text = source_file("golang/probe.go", r"""package probe

func Get(key uint64) (uint64, bool, error) { return probe(key) }
"""))
example(accepts = "results_hold_no_options", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""pub fn get(key: u64) -> Result<u64> { probe(key) }
"""))

check("allocators_answer_null", paths = ["include/*.hpp", "cpp/*.hpp"], view = "code",
      patterns = {"thrown": r"\bthrow\s+[A-Za-z_:]|\ballocate_(or_throw|nothrow)\w*"},
      message = "{path} throws from library code; `allocate` answers null and a container turns it into a status:")
example(rejects = "allocators_answer_null", path = "cpp/@project_include_prefix@/probe.hpp", text = source_file("cpp/@project_include_prefix@/probe.hpp", r"""inline void probe() noexcept(false) { throw std::bad_alloc(); }
"""))
example(accepts = "allocators_answer_null", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline int *probe() noexcept { return nullptr; }
"""))

check("concepts_say_readable", paths = ["*.hpp", "*.cuh"], view = "code",
      patterns = {"access": r"\bconcept\s+an?_(mutable|const)_"},
      message = "{path} names a concept's access `mutable` or `const`; say `a_writable_` or `a_readable_`:")
example(rejects = "concepts_say_readable", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""template <typename type_>
concept a_mutable_probe = requires(type_ &value) { value.reset(); };
"""))

check("ownership_flags_absent", paths = ["python/*.c", "python/*.h", "javascript/*.c", "rust/*.rs", "*.mojo", "swift/*.swift"], view = "code",
      patterns = {"flag": r"\b(int|bool)\s+(const\s+)?(got|have|owns)_\w+|\b(owned|owns_\w+)\s*:\s*[Bb]ool\b"},
      message = "{path} tracks ownership in a flag; zero what is not held yet, so one cleanup releases it all:")
example(rejects = "ownership_flags_absent", path = "python/probe.c", text = source_file("python/probe.c", r"""static int probe(void) { int got_buffer = 0; return got_buffer; }
"""))

def _rust_scope_last(c):
    lines = c.lines(view = "code")
    early = [line for line in added_hit_lines(c, ["scope"])
             if re.search(r"Scope<[^>]*>,\s*[a-z_]\w*\s*:", lines[line - 1]) or
                (re.search(r"Scope<[^>]*>,\s*$", lines[line - 1]) and line < len(lines) and re.match(r"\s*[a-z_]\w*\s*:", lines[line]))]
    if not early:
        return []
    return [c.deny(early, "%s takes the stream's scope before other arguments; it goes last in every verb:" % c.path())]

check("rust_scope_last", _rust_scope_last, paths = ["rust/*.rs"], view = "code", patterns = {"scope": r"\bscope\s*:.*Scope<"})
example(rejects = "rust_scope_last", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""pub fn probe<'scope>(
    scope: &'scope Scope<'scope, '_, CUDA>,
    count: usize,
) {}
"""))
example(accepts = "rust_scope_last", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""pub fn probe<'scope>(
    count: usize,
    scope: &'scope Scope<'scope, '_, CUDA>,
) {}
"""))

# endregion Failures, Lifetimes and Names

# region Commit Messages

APPROVED_VERBS = "Add|Break|Chore|Docs|Fix|Improve|Make"

def message_payload(c):
    """The message lines git keeps, without its `#` comments."""
    return [line for line in c.message().split("\n") if not line.startswith("#")]

def message_subject(c):
    for line in message_payload(c):
        if re.search(r"[^\s]", line):
            return line
    return ""

def _message_subject(c):
    subject = message_subject(c)
    if re.match(r"(Merge|fixup!|squash!|Release:)", subject):
        return []
    verdicts = []
    if c.read("index", "VERSION") != c.read("head", "VERSION"):
        verdicts.append(c.deny(None, "VERSION only changes in a 'Release: vX.Y.Z' commit."))
    if not re.match("(" + APPROVED_VERBS + r"): `?([A-Z]|[a-z_][a-z0-9_]*(\(\)|_[a-z0-9_]+))", subject):
        verdicts.append(c.deny(None, "the subject must be '<Verb>: <Capitalized summary>' with an approved verb:\n" +
                                     "            %s. A leading code identifier keeps its own case.\n" % APPROVED_VERBS.replace("|", " ") +
                                     "            Got: %s" % (subject or "<empty>")))
    if re.search(r"(?i)\b(the way|as|like) [^,]+ (does|did|would|says)\b", subject):
        verdicts.append(c.deny(None, "the subject compares to something else rather than naming what changed;\n" +
                                     "            say what the code now does. Got: %s" % subject))
    return verdicts

check("message_subject", _message_subject, trigger = "commit")
example(rejects = "message_subject", message = r"""Refactor: Split the dispatch table
""")
example(rejects = "message_subject", message = r"""Fix: split the dispatch table
""")
example(accepts = "message_subject", message = r"""Improve: Split the dispatch table
""")
example(rejects = "message_subject", message = r"""Build: Split the dispatch table
""")
example(accepts = "message_subject", message = r"""Merge branch 'main-dev' into feature
""")
example(rejects = "message_subject", message = r"""Fixed: Unlock earlier stores when a later one refuses a group commit
""")
example(rejects = "message_subject", path = "VERSION", head = "1.0.0\n", text = "", message = "Make: Drop the version file\n")

def release_values(version):
    """The placeholders a release site may spell: the version, its numeric core and that core's fields."""
    core = version.split("-")[0]
    fields = core.split(".")
    return {"version": version, "core": core, "major": fields[0], "minor": fields[1], "patch": fields[2],
            "core_pattern": re.escape(core)}

def release_site_current(c, site, values):
    """Whether one `release_sites` entry of the staged tree carries the release."""
    text = c.read("index", site["path"])
    lines = [] if text == None else text.split("\n")
    if text != None and text.endswith("\n"):
        lines.pop()
    kind = site["kind"]
    if kind == "equals":
        return text != None and text.rstrip("\n") == site["text"].format(**values)
    if kind == "line":
        return site["text"].format(**values) in lines
    if kind == "contains":
        expected = site["text"].format(**values)
        return any([expected in line for line in lines])
    if kind == "stamped":
        stamped = [line for line in lines if line.startswith(site["prefix"])]
        expected = site["text"].format(**values)
        return len(stamped) > 0 and all([line == expected for line in stamped])
    if kind == "after":
        expected = site["text"].format(**values)
        return any([lines[index] == site["anchor"] and expected in lines[index:index + 2] for index in range(len(lines))])
    if kind == "matches":
        return any([re.search(site["pattern"].format(**values), line) for line in lines])
    if kind == "only":
        found = {}
        for line in lines:
            for pattern, group in site["patterns"]:
                match = re.search(pattern, line)
                if match:
                    found[match.group(group)] = True
                    break
        return sorted(found.keys()) == [values["version"]]
    if kind == "count":
        counted = [line for line in lines if re.search(site["pattern"], line) and not re.search(site["exclude"], line)]
        return len(counted) == site["count"]
    fail("unknown release site kind: " + kind)

def _message_release(c):
    subject = message_subject(c)
    if not subject.startswith("Release:") or re.match(r"(Merge|fixup!|squash!)", subject):
        return []
    version = re.fullmatch(r"Release: v([0-9]+\.[0-9]+\.[0-9]+(-rc\.[0-9]+)?)", subject)
    if not version:
        return [c.deny(None, "a release subject is exactly 'Release: vX.Y.Z' or 'Release: vX.Y.Z-rc.N'.\n" +
                             "            Got: %s" % subject)]
    values = release_values(version.group(1))
    stale = [site.get("label", site["path"]) for site in c.setting("release_sites") if not release_site_current(c, site, values)]
    if re.search(r'"0{64}"', c.read("index", "Package.swift") or ""):
        stale.append("Package.swift:checksum")
    if not stale:
        return []
    return [c.deny(None, "these staged files don't carry %s: %s" % (values["version"], " ".join(stale)))]

check("message_release", _message_release, trigger = "commit")
example(rejects = "message_release", message = r"""Release: 1.0.0
""")
example(accepts = "message_release", message = r"""Fix: Unlock earlier stores when a later one refuses a group commit
""")

def columns(text):
    """Counts UTF-8 characters rather than bytes, so an arrow takes one column."""
    return len(re.sub("[\x80-\xbf]", "", text))

def _message_widths(c):
    widths = []
    subject_seen = False
    for number, line in enumerate(message_payload(c), 1):
        if not subject_seen and re.search(r"[^\s]", line):
            subject_seen = True
            if not re.match(r"(Merge|Release:|fixup!|squash!)", line) and columns(line) > 80:
                widths.append("title: %d characters, over 80" % columns(line))
            continue
        if subject_seen and not re.search(r"https?://", line) and not re.match(r"(    |\t)", line) and columns(line) > 100:
            widths.append("line %d: %d columns, over 100" % (number, columns(line)))
    if not widths:
        return []
    return [c.deny(widths, "a title runs to at most 80 characters and a body line to 100 columns, unless it holds a URL\n" +
                           "            or is indented code:")]

check("message_widths", _message_widths, trigger = "commit")
example(rejects = "message_widths", message = r"""Fix: Unlock every earlier store when a later one refuses a group commit across collections
""")

ATTRIBUTION = (r"(?i)co-authored-by:.*(\[bot\]|\bbot\b|claude|chatgpt|gpt-[0-9]|openai|copilot|gemini|\bbard\b|cursor|codeium|devin)" +
               r"|generated (with|by).*\b(ai|llm|claude|chatgpt|gpt|copilot|gemini|cursor|anthropic|openai)\b" +
               r"|\b(anthropic|openai)\.com|claude\.ai|chatgpt\.com|claude-session|🤖")

def _message_attribution(c):
    offenders = ["%d:%s" % (number, line) for number, line in enumerate(message_payload(c), 1) if re.search(ATTRIBUTION, line)]
    if not offenders:
        return []
    return [c.deny(offenders, "the message carries AI-assistant attribution; authorship is the human who committed:")]

check("message_attribution", _message_attribution, trigger = "commit")
example(rejects = "message_attribution", message = r"""Fix: Split the dispatch table

Co-Authored-By: Claude <noreply@anthropic.com>
""")
example(rejects = "message_attribution", message = r"""Fix: Split the dispatch table

https://claude.ai/code/session_01
""")
example(accepts = "message_attribution", message = r"""Improve: Split the dispatch table

Each generation of the table keeps its own entries.
""")

# endregion Commit Messages
