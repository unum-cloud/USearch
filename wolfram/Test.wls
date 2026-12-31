#!/usr/bin/env wolframscript
(* ::Package:: *)

(* :Title: Test *)
(* :Author: Ash Vardanian *)
(* :Date: May 4, 2023 *)
(* :Summary: The binding's checks: managed handles, receivers and arenas over a built usearch_wolfram
    library, exiting non-zero at the first failure. *)
(* :Usage: wolframscript -file wolfram/Test.wls [path/to/usearch_wolfram] *)

$library = If[Length[$ScriptCommandLine] > 1, $ScriptCommandLine[[2]], "build_release/usearch_wolfram.so"]

(* The package finds the library by its bare name, so its directory leads the search path. *)
PrependTo[$LibraryPath, DirectoryName[ExpandFileName[$library]]]
Get[FileNameJoin[{DirectoryName[$InputFileName], "USearch.wl"}]]
Print["Package Loaded: ", VersionName[]]

Expect[label_String, actual_, expected_] := If[actual =!= expected,
    Print["FAILED: ", label, " - expected ", InputForm[expected], ", got ", InputForm[actual]]; Exit[1]]

(* Keys are integers below 2^128, so a UUID is the number its hexadecimal digits spell. *)
$uuid = FromDigits[StringDelete["5f9c2b71-8e4d-4a63-b2f1-0c7a9d3e6b58", "-"], 16]

$executor = ExecutorForRAM[]
Print["New Executor: ", $executor]
$arena = ArenaInit["Executor" -> $executor, "Residency" -> "ram"]
$local = ArenaInit[]
Expect["a host arena", ArenaResidency[$arena], "ram"]
Expect["an arena for the calling thread", ArenaResidency[$local], "ram"]
Expect["an unknown mood", First[ExecutorDrain[$executor, "chill"]], "invalid-argument"]

Expect["an unknown quantization", First[DenseInitRAM["inner", "f24", 5]], "unknown-kind"]
Expect["a quantization the engine never stores", First[DenseInitRAM["inner", "f32", 5]], "unknown-kind"]
$index = DenseInitRAM["inner", "bf16", 5]
Print["New Index: ", $index]
Expect["a reservation", DenseReserve[$index, 10], Null]
Expect["the frozen geometry", KeyTake[DenseDescribe[$index], {"Metric", "Quantization", "Dimensions", "Size"}],
    <|"Metric" -> "inner", "Quantization" -> "bf16", "Dimensions" -> 5, "Size" -> 0|>]

(* One identity too wide for a machine integer and one plain integer, so the batch exercises both. *)
$rows = {{1.0, 2.0, 3.0, 4.0, 5.0}, {5.0, 4.0, 3.0, 2.0, 1.0}};
$typed = NumericArray[$rows, "Real32"];
Expect["an insertion", DenseInsert[DenseIndexOn[$index, $executor], {$uuid, 43}, $typed], Null]
Expect["the size after insertion", DenseDescribe[$index]["Size"], 2]
Expect["a narrow row", First[DenseInsert[$index, {44}, {{1.0, 2.0}}]], "shape-mismatch"]
Expect["one key per vector", First[DenseInsert[$index, {44}, $rows]], "shape-mismatch"]

(* A search lands in an arena and answers each query's keys and scores, as many as it found. *)
$matches = DenseSearch[DenseIndexOn[$index, $executor], $typed, 10, $arena]
Print["Searched: ", $matches]
Expect["the keys of a batch", $matches["Keys"], {{$uuid, 43}, {43, $uuid}}]
Expect["the scores of a batch", Length /@ $matches["Scores"], {2, 2}]
Expect["the calling thread", DenseSearch[$index, $rows, 10, $local]["Keys"], $matches["Keys"]]
Expect["a result outlives its arena's next call", DenseSearch[$index, {Last[$rows]}, 1, $arena]["Keys"], {{43}}]
Expect["the earlier result", $matches["Keys"], {{$uuid, 43}, {43, $uuid}}]
Expect["no arena", Head[DenseSearch[$index, $rows, 10]], DenseSearch]
Expect["an executor's arena without a residency", ArenaInit["Executor" -> $executor][[1]], "invalid-argument"]
(* Memory the host may not read is never copied out: a search into such an arena is refused. *)
$gpu = ExecutorForVRAM[]
If[!FailureQ[$gpu], With[{arena = ArenaInit["Executor" -> $gpu, "Residency" -> "vram"]},
    Expect["device memory", ArenaResidency[arena], "vram"];
    Expect["a host read of device memory", First[DenseSearch[$index, $rows, 1, arena]], "device"]]]
If[!FailureQ[$gpu], Expect["a host arena of a GPU executor",
    ArenaResidency[ArenaInit["Executor" -> $gpu, "Residency" -> "ram"]], "ram"]]
If[!FailureQ[$gpu], Expect["a GPU arena without its executor",
    First[DenseSearch[$index, $rows, 1, ArenaInit["Executor" -> $gpu, "Residency" -> "ram"]]], "device"]]
Expect["device memory without a GPU executor", First[ArenaInit["Residency" -> "vram"]], "device"]
Expect["a GPU name without a number", First[DeviceFromName["cuda"]], "invalid-argument"]
Expect["a GPU listing", ListQ[GPUDevices[]], True]
Expect["a negative wanted", First[DenseSearch[$index, $rows, -1, $arena]], "invalid-argument"]
Expect["arguments of the wrong type", First[Quiet[DenseSearch[$index, {{"one"}}, 1, $arena]]], "invalid-argument"]
Expect["non-real typed rows", First[DenseSearch[$index, NumericArray[{{1, 2, 3, 4, 5}}, "Integer32"], 1, $arena]],
    "shape-mismatch"]
Expect["a negative expansion", First[DenseSearch[$index, $typed, 1, $arena, "ExpansionFactor" -> -1]],
    "invalid-argument"]
Expect["an empty batch", DenseInsert[$index, {}, {}], Null]
Expect["no queries", DenseSearch[$index, {}, 10, $arena], <|"Keys" -> {}, "Scores" -> {}|>]

(* The defaults make an angular bf16 index, and a scan scores every entry exactly, so each vector finds itself first. *)
$scanned = DenseInitRAM[5]
Expect["the default geometry", KeyTake[DenseDescribe[$scanned], {"Metric", "Quantization"}],
    <|"Metric" -> "angular", "Quantization" -> "bf16"|>]
Expect["a reservation to scan", DenseReserve[$scanned, 2], Null]
Expect["an insertion to scan", DenseInsert[$scanned, {$uuid, 43}, $rows], Null]
Expect["a scan", First /@ DenseSearch[$scanned, $rows, 2, $local, "Traversal" -> "scan"]["Keys"], {$uuid, 43}]
Expect["an unknown traversal", First[DenseSearch[$scanned, $rows, 2, $local, "Traversal" -> "sweep"]],
    "invalid-argument"]

Expect["a drain", ExecutorDrain[$executor, "parked"], Null]
Expect["an arena no constructor made", First[DenseSearch[$index, $rows, 10, Arena[0]]], "uninitialized"]

(* One arena serves get and multiply in turn, and each result outlives its reuse. *)
Expect["a stored vector", DenseGet[$index, 43, $arena], {Last[$rows]}]
Expect["an absent key", DenseGet[$index, 99, $local], {}]
Expect["the entries under a key", DenseCount[$index, $uuid], 1]
$products = DenseMultiply[DenseIndexOn[$index, $executor], $rows, $arena]
Expect["the product offsets", $products["Offsets"], {0, 2, 4}]
Expect["the product keys", Sort /@ TakeList[$products["Keys"], {2, 2}], {Sort[{$uuid, 43}], Sort[{$uuid, 43}]}]
Expect["the products scored", $products["Required"], 4]
Print["Products: ", $products["Scores"]]
$sparse = DenseMultiply[$index, $typed, {43, $uuid}, $arena];
Expect["sparse columns follow explicit keys", Normal[$sparse], $rows . Transpose[Reverse[$rows]]]
Expect["unknown product columns", First[DenseMultiply[$index, $rows, {43}, $arena]], "invalid-argument"]

Expect["viewed rows are unchanged", Normal[$typed], $rows]
Expect["single-row queries scored late-interaction style",
    Differences[DenseMaxsim[DenseIndexOn[$index, $executor], $typed, 1, 10, $arena, "ExpansionFactor" -> 0]["Offsets"]],
    {2, 2}]
Expect["a zero wanted lands every scored key", And @@ MapThread[GreaterEqual,
    Differences[DenseMaxsim[$index, $typed, 1, #, $arena]["Offsets"]] & /@ {0, 1}], True]

Expect["a refinement", With[{report = DenseRefine[DenseIndexOn[$index, $executor]]},
    {MemberQ[{"none", "improved", "converged", "stalled", "stopped"}, report["Verdict"]],
        report["Reachability"] === DenseHealth[$index]}],
    {True, True}]
(* A plan keeps its round for the next call naming it, and only a receiver on an executor opens one. *)
$plan = PlanInit[$index, $executor]
Expect["an empty plan", PlanProgress[$plan]["Phase"], "none"]
Expect["a planned round", AssociationQ[DenseRefine[DenseIndexOn[$index, $executor], "Plan" -> $plan]], True]
Expect["a plan that ran its round", PlanProgress[$plan]["Phase"], "done"]
Expect["a deferred finish", DeferredWait[DenseRefinePlanFinish[DenseIndexDeferred[$index, $executor], $plan]][
    "Reachability"]["Audited"], 2]
Expect["a second finish", First[DenseRefinePlanFinish[DenseIndexOn[$index, $executor], $plan]], "invalid-argument"]
Expect["a plan on the calling thread", First[DenseRefine[$index, "Plan" -> PlanInit[$index, $executor]]], "invalid-argument"]
Expect["a recut keeps every entry", {AssociationQ[DenseReshard[DenseIndexOn[$index, $executor], {$index}, {$index},
    "MemoryDomains" -> {}, "ShardCapacity" -> 8]], DenseDescribe[$index]["Size"]}, {True, 2}]
$source = DenseInitRAM["inner", "bf16", 5]
$gathered = DenseInitRAM["inner", "bf16", 5]
Expect["a source insertion", DenseInsert[$source, {44}, {First[$rows]}], Null]
Expect["a gather empties its other sources into the target", {AssociationQ[DenseReshard[$gathered,
    {$gathered, $source}, {$gathered}]], DenseDescribe[$gathered]["Size"], DenseDescribe[$source]["Size"]},
    {True, 1, 0}]
Expect["an empty source list is the library's to refuse", First[DenseReshard[$index, {}, {$index}]], "invalid-argument"]
Expect["an audit", KeyTake[DenseHealth[$index], {"Audited", "Reachable"}], <|"Audited" -> 2, "Reachable" -> 2|>]

$checkpoint = FileNameJoin[{$TemporaryDirectory, "usearch-test-wolfram.safegraphs"}]
Expect["a save", DenseSave[DenseIndexOn[$index, $executor], $checkpoint], Null]
$loaded = DenseLoadRAM[$checkpoint, "Executor" -> $executor]
Expect["a checkpoint round trip", DenseDescribe[$loaded]["Size"], 2]
$nvme = DenseViewNVME[$checkpoint];
Expect["an NVMe view without a key table refuses key lookups", First[DenseCount[$nvme, $uuid]], "unsupported"]
$drives = ExecutorForNVME["Threads" -> 1]
Expect["an NVMe executor opens the engine it names",
    Head[ExecutorForNVME["Threads" -> 1, "NVMEClass" -> "posix"]], Executor]
Expect["an unknown NVMe class", First[ExecutorForNVME["NVMEClass" -> "unrecognized"]], "invalid-argument"]
Expect["an unknown CPU class ceiling", First[ExecutorForNVME["CPUClassCeiling" -> "unrecognized"]], "invalid-argument"]
Expect["a lone monolith has no manifest to load writable",
    First[DenseLoadNVME[$checkpoint, "Executor" -> $drives]], "unsupported"]
Expect["an NVMe view counts through its key table", DenseCount[DenseIndexOn[
    DenseViewNVME[$checkpoint, "Executor" -> $drives, "KeyTableLimit" -> 2^62], $drives], $uuid], 1]
Expect["the checkpoint metadata", DenseMetadataRead[$checkpoint],
    <|"Metric" -> "inner", "Quantization" -> "bf16", "Dimensions" -> 5,
        "Connectivity" -> DenseDescribe[$index]["Connectivity"]|>]
$monolith = DenseSaveBuffer[$index, $local]
Expect["a buffer round trip", DenseDescribe[DenseLoadRAMBuffer[$monolith]]["Size"], 2]
(* The engine declares views before it serves them, so only the refusal is checked there. *)
$viewed = DenseViewRAM[$checkpoint]
If[FailureQ[$viewed],
    Expect["a view the build does not serve yet", $viewed[[1]], "unsupported"],
    Expect["a viewed index refuses writes", First[DenseInsert[$viewed, {45}, {First[$rows]}]], "read-only"]]
Print["Saved and Loaded"]

Expect["a clear", DenseClear[$loaded], Null]
Expect["the size after clearing", DenseDescribe[$loaded]["Size"], 0]
Expect["empty sparse products", Normal[DenseMultiply[$loaded, $typed, {43, $uuid}, $local]], ConstantArray[0, {2, 2}]]
Expect["no matches in an empty index", DenseSearch[$loaded, $typed, 2, $local],
    <|"Scores" -> {{}, {}}, "Keys" -> {{}, {}}|>]

(* Each basic family prefixes its verbs with its name, so one function runs what test/modalities.py runs per family. *)
verbOf[family_String, verb_String] := Symbol["USearch`" <> family <> verb]

(* An observation at each position, every other field unrecorded. *)
located[latitudes_List, longitudes_List] :=
    Join[Transpose[{latitudes, longitudes}], ConstantArray[Missing[], {Length[latitudes], 9}], 2]

(* Random entries in the form each family's insertion takes, one per key. *)
entriesOf["Sequence", count_Integer, seed_Integer] :=
    (SeedRandom[seed]; Table[RandomInteger[{97, 122}, RandomInteger[{8, 16}]], count])
entriesOf["Shapes", count_Integer, seed_Integer] :=
    (SeedRandom[seed]; Table[RandomReal[1, {RandomInteger[{4, 12}], 3}], count])
entriesOf["Geospatial", count_Integer, seed_Integer] :=
    (SeedRandom[seed]; located[RandomReal[{-60, 60}, count], RandomReal[{-180, 180}, count]])

(* A host index of the family holding count entries under consecutive keys from first. *)
build[family_String, count_Integer, first_Integer : 0, seed_Integer : 0] := With[{index = verbOf[family, "InitRAM"][]},
    Expect[family <> ": a build", verbOf[family, "Insert"][verbOf[family, "IndexOn"][index, $executor],
        Range[first, first + count - 1], entriesOf[family, count, seed]], Null];
    index]

sizeOf[family_String, index_] := verbOf[family, "Describe"][index]["Size"]
(* A geospatial count answers the entries alone, and the others add the extent of their payloads. *)
entriesUnder[family_String, index_, key_Integer] :=
    Replace[verbOf[family, "Count"][index, key], tally_Association :> tally["Entries"]]
(* The frozen settings a checkpoint's metadata answers, as a live index describes them; a geospatial checkpoint
   freezes only its connectivity, which answers as a bare integer. *)
metadataOf["Sequence", description_Association] :=
    KeyTake[description, {"Metric", "Connectivity", "Classes", "SketchBytes"}]
metadataOf["Shapes", description_Association] :=
    KeyTake[description, {"Metric", "Quantization", "Points", "Connectivity"}]
metadataOf["Geospatial", description_Association] := description["Connectivity"]

(* The cases every basic family shares: rounds, plans, deferred calls, composition and checkpoints. *)
checkFamily[family_String] := Module[{verb = verbOf[family, #] &, say = family <> ": " <> # &, on, deferred, index,
        report, plan, pending, first, donors, second, checkpoint, loaded, vram},
    on = verb["IndexOn"][#, $executor] &;
    deferred = verb["IndexDeferred"][#, $executor] &;

    vram = verb["InitVRAM"]["Devices" -> {0}];
    Expect[say["a VRAM index or the library's refusal"], If[FailureQ[vram],
        !MemberQ[{"success", "deferred"}, vram[[1]]], verb["Describe"][vram]["GPUClass"] =!= "unknown"], True];

    index = build[family, 64];
    report = verb["Refine"][on[index]];
    Expect[say["a refinement's verdict"],
        MemberQ[{"none", "improved", "converged", "stalled", "stopped"}, report["Verdict"]], True];
    Expect[say["a refinement changes only what it reselected"], report["Changed"] <= report["Reselected"], True];
    Expect[say["a refinement audits every entry"], report["Reachability"]["Audited"], 64];
    Expect[say["a refined entry stays findable"], entriesUnder[family, index, 17], 1];

    index = verb["InitRAM"][];
    pending = verb["Insert"][deferred[index], Range[0, 63], entriesOf[family, 64, 0]];
    Expect[say["a deferred insertion"], {Head[pending], MemberQ[{"deferred", "success"}, DeferredStatus[pending]]},
        {DeferredCall, True}];
    Expect[say["a deferred insertion waited on"], DeferredWait[pending], Null];
    Expect[say["a deferred call answers once"], DeferredStatus[pending], "uninitialized"];
    Expect[say["the entries a deferred insertion added"], sizeOf[family, index], 64];
    plan = PlanInit[index, $executor];
    Expect[say["an empty plan"], PlanProgress[plan]["Phase"], "none"];
    Expect[say["a planned round"], AssociationQ[verb["Refine"][on[index], "Plan" -> plan]], True];
    Expect[say["a plan that ran its round"], {PlanProgress[plan]["Phase"],
        PlanProgress[plan]["Completed"] <= PlanProgress[plan]["Total"]}, {"done", True}];
    Expect[say["a deferred finish"],
        DeferredWait[verb["RefinePlanFinish"][deferred[index], plan]]["Reachability"]["Audited"], 64];
    Expect[say["a second finish"], First[verb["RefinePlanFinish"][on[index], plan]], "invalid-argument"];
    plan = PlanInit[index, $executor];
    verb["Refine"][on[index], "Plan" -> plan];
    Expect[say["an insertion beside an open plan"],
        First[verb["Insert"][on[index], Range[64, 127], entriesOf[family, 64, 64]]], "contended"];
    plan = None;
    Expect[say["an insertion past a released plan"],
        verb["Insert"][on[index], Range[64, 127], entriesOf[family, 64, 64]], Null];
    Expect[say["a plan made over another index"],
        First[verb["Refine"][on[verb["InitRAM"][]], "Plan" -> PlanInit[index, $executor]]], "invalid-argument"];
    Expect[say["a plan on the calling thread"],
        With[{fresh = verb["InitRAM"][]}, First[verb["Refine"][fresh, "Plan" -> PlanInit[fresh, $executor]]]], "invalid-argument"];

    first = build[family, 32];
    donors = {build[family, 32, 32, 1], build[family, 32, 64, 2]};
    Expect[say["a gather"], AssociationQ[verb["Reshard"][on[first], Join[{first}, donors], {first}]], True];
    Expect[say["a gather takes every entry"], {sizeOf[family, first], entriesUnder[family, first, 40],
        entriesUnder[family, first, 80], sizeOf[family, #] & /@ donors}, {96, 1, 1, {0, 0}}];

    index = build[family, 16];
    Expect[say["a recut of one handle"], First[verb["Reshard"][on[index], {index}, {index}]], "unsupported"];
    Expect[say["a refused recut keeps every entry"], sizeOf[family, index], 16];
    first = build[family, 8];
    second = build[family, 8, 8, 1];
    Expect[say["an empty source list"], First[verb["Reshard"][on[first], {}, {first}]], "invalid-argument"];
    Expect[say["a repeated source"], First[verb["Reshard"][on[first], {first, first}, {first}]], "invalid-argument"];
    Expect[say["a target holding foreign entries"], First[verb["Reshard"][on[first], {first}, {second}]],
        "config-mismatch"];
    Expect[say["a list naming no index"], Head[verb["Reshard"][on[first], {first, 1}, {first}]], verb["Reshard"]];
    Expect[say["every refusal leaves the entries in place"], {sizeOf[family, first], sizeOf[family, second]}, {8, 8}];

    checkpoint = FileNameJoin[{$TemporaryDirectory, "usearch-test-wolfram-" <> ToLowerCase[family] <> ".safegraphs"}];
    Expect[say["a save"], verb["Save"][on[index], checkpoint], Null];
    loaded = verb["LoadRAM"][checkpoint, "Executor" -> $executor];
    Expect[say["a checkpoint round trip"], {sizeOf[family, loaded], entriesUnder[family, loaded, 9]}, {16, 1}];
    Expect[say["the checkpoint metadata"], verb["MetadataRead"][checkpoint],
        metadataOf[family, verb["Describe"][index]]];
    Expect[say["a buffer round trip"], sizeOf[family, verb["LoadRAMBuffer"][verb["SaveBuffer"][index, $local]]], 16];
    DeleteFile[checkpoint]]

(* The basic families take their own entries, and each one searched for comes back first under its own key. A member
   the build leaves out of its list is skipped, and a family without its default refuses its constructor instead. *)
compiledQ[mask_Integer, value_Integer] := BitGet[mask, value] == 1
skipped[reason_String] := Print["Skipped: built without ", reason]
defaultCompiledQ["Sequence"] := compiledQ[SequenceMetricsCompiled[], 3]
defaultCompiledQ["Shapes"] := compiledQ[ShapesMetricsCompiled[], 1]
defaultCompiledQ["Geospatial"] := GeospatialRelationsCompiled[] != 0
(* Similarities of A, C, G and T to themselves, and of A and G to each other, at the byte values they share. *)
nucleotides[self_Integer, near_Integer] := Normal[SparseArray[Join[Thread[({#, #} & /@ (ToCharacterCode["ACGT"] + 1)) ->
    self], {{66, 72} -> near, {72, 66} -> near}], {256, 256}]]

If[defaultCompiledQ["Sequence"],
    $sequences = SequenceInitRAM[];
    Expect["a fresh sequence index", KeyTake[SequenceDescribe[$sequences], {"Metric", "Size", "GPUClass"}],
        <|"Metric" -> "utf8-containment", "Size" -> 0, "GPUClass" -> "unknown"|>];
    Expect["a sequence index on a CPU class", SequenceDescribe[$sequences]["CPUClass"] =!= "unknown", True];
    Expect["text, bytes and byte values in one batch", SequenceInsert[SequenceIndexOn[$sequences, $executor],
        {1, 2, 3}, {"kitten", ByteArray[ToCharacterCode["sitting"]], ToCharacterCode["mitten"]}], Null];
    Expect["the size after a sequence insertion", SequenceDescribe[$sequences]["Size"], 3];
    $found = SequenceSearch[$sequences, {"sitting"}, 1, $local];
    Expect["a sequence finds itself", $found["Keys"], {{2}}];
    Expect["a sequence at distance zero", First[First[$found["Scores"]]] == 0, True];
    Expect["the sequences under a key", Normal /@ SequenceGet[$sequences, 2, $local], {ToCharacterCode["sitting"]}];
    Expect["the sequence tally under a key", SequenceCount[$sequences, 2],
        <|"Entries" -> 1, "TotalBytes" -> 7, "LargestBytes" -> 7|>];
    Expect["a verb takes only its own family's receivers", Head[ShapesDescribe[$sequences]], ShapesDescribe];
    Expect["a containment refuses costs", FailureQ[SequenceInitRAM["utf8-containment",
        "Similarities" -> nucleotides[2, 0], "Gap" -> 2]], True];
    Expect["a containment finds the text holding a query whatever the case",
        With[{index = SequenceInitRAM["utf8-containment"]},
            SequenceInsert[index, {1, 2}, {"the quick brown fox jumps over the lazy dog",
                "a journey of a thousand miles begins with a single step"}];
            First[First[SequenceSearch[index, {"BROWN FOX jumps"}, 2, $local]["Keys"]]]], 1],
    Expect["a sequence index without its default metric", First[SequenceInitRAM[]], "unsupported"];
    skipped["utf8-containment in USEARCH_SEQUENCE_METRICS"]]
If[compiledQ[SequenceMetricsCompiled[], 2],
    Expect["the metric a sequence index froze", SequenceDescribe[SequenceInitRAM["dna-overlap"]]["Metric"],
        "dna-overlap"];
    Expect["an overlap finds the read a query reverse complements", With[{index = SequenceInitRAM["dna-overlap"]},
        SequenceInsert[index, {1, 2, 3}, {"ACGTTGCAAGGCTTAACCGGTTACGATCGA", "GGCTTAACCGGTTACGATCGATTTGCAGCA",
            "TTTTTTTTTTTTTTTTTTTTTTTTTTTTTT"}];
        With[{found = SequenceSearch[index, {"TGCTGCAAATCGATCGTAACCGGTTAAGCC"}, 2, $local]},
            {First[First[found["Keys"]]], First[First[found["Scores"]]] == 0}]], {2, True}],
    skipped["dna-overlap in USEARCH_SEQUENCE_METRICS"]]
If[compiledQ[SequenceMetricsCompiled[], 1],
    Expect["an alignment under costs ranks a near substitution above a far one", With[{index = SequenceInitRAM[
        "protein-alignment", "Similarities" -> nucleotides[4, 3], "Gap" -> 4]},
        SequenceInsert[index, {1, 2}, {"GCGTTGCAACGT", "CCGTTGCAACGT"}];
        With[{found = SequenceSearch[index, {"ACGTTGCAACGT"}, 2, $local]},
            {First[First[found["Keys"]]], Less @@ First[found["Scores"]]}]], {1, True}],
    skipped["protein-alignment in USEARCH_SEQUENCE_METRICS"]]

SeedRandom[42];
$points = RandomReal[1, {#, 3}] & /@ {5, 9, 13};
If[defaultCompiledQ["Shapes"],
    $shapes = ShapesInitRAM[];
    Expect["a fresh shapes index", KeyTake[ShapesDescribe[$shapes], {"Metric", "Quantization", "Size", "GPUClass"}],
        <|"Metric" -> "chamfer", "Quantization" -> "f32", "Size" -> 0, "GPUClass" -> "unknown"|>];
    Expect["a shapes index on a CPU class", ShapesDescribe[$shapes]["CPUClass"] =!= "unknown", True];
    Expect["shapes of different point counts in one batch", ShapesInsert[$shapes, {1, 2, 3}, $points], Null];
    Expect["the points stored", KeyTake[ShapesDescribe[$shapes], {"Size", "TotalPoints"}],
        <|"Size" -> 3, "TotalPoints" -> 27|>];
    Expect["a shape finds itself", ShapesSearch[$shapes, {Last[$points]}, 1, $local]["Keys"], {{3}}];
    Expect["a shape in its inserted pose",
        Max[Abs[Flatten[First[ShapesGet[$shapes, 3, $local]] - Last[$points]]]] < 10^-6, True];
    Expect["the shapes tally under a key", ShapesCount[$shapes, 3],
        <|"Entries" -> 1, "TotalPoints" -> 13, "LargestPoints" -> 13|>],
    Expect["a shapes index without its default metric", First[ShapesInitRAM[]], "unsupported"];
    skipped["chamfer in USEARCH_SHAPES_METRICS"]]
If[compiledQ[ShapesMetricsCompiled[], 2],
    Expect["the metric a shapes index froze", ShapesDescribe[ShapesInitRAM["hausdorff"]]["Metric"], "hausdorff"],
    skipped["hausdorff in USEARCH_SHAPES_METRICS"]]

$stops = located[{48.8566, 52.52, 40.7128}, {2.3522, 13.405, -74.006}];
Which[!defaultCompiledQ["Geospatial"],
    Expect["a geospatial index without any relation", First[GeospatialInitRAM[]], "unsupported"];
    skipped["any relation in USEARCH_GEOSPATIAL_RELATIONS"],
  !compiledQ[GeospatialRelationsCompiled[], 1],
    skipped["near in USEARCH_GEOSPATIAL_RELATIONS"],
  True,
    $geospatial = GeospatialInitRAM[];
    Expect["a fresh geospatial index", KeyTake[GeospatialDescribe[$geospatial], {"Size", "GPUClass"}],
        <|"Size" -> 0, "GPUClass" -> "unknown"|>];
    Expect["a geospatial index on a CPU class", GeospatialDescribe[$geospatial]["CPUClass"] =!= "unknown", True];
    Expect["observations with unrecorded fields", GeospatialInsert[$geospatial, {1, 2, 3}, $stops], Null];
    $found = GeospatialSearch[$geospatial, {$stops[[2]]}, 1, $local];
    Expect["an observation finds itself", $found["Keys"], {{2}}];
    Expect["an observation at zero chord metres", First[First[$found["Scores"]]] == 0, True];
    Expect["an observation within its stored rounding", With[{row = First[GeospatialGet[$geospatial, 2, $local]]},
        {Max[Abs[row[[;; 2]] - {52.52, 13.405}]] < 10^-5, row[[3]]}], {True, Missing["NotRecorded"]}];
    Expect["the observations under a key", GeospatialCount[$geospatial, 2], 1];
    (* Two observations a kilometre apart fall inside a two-kilometre radius, and a far one does not. *)
    $nearby = GeospatialInitRAM[];
    Expect["observations a kilometre apart", GeospatialInsert[$nearby, {1, 2, 3},
        located[{48.8566, 48.8656, 52.52}, {2.3522, 2.3522, 13.405}]], Null];
    Expect["only the entries inside the radius",
        Sort[GeospatialWithin[$nearby, {First[$stops]}, 2000., $local]["Keys"]], {1, 2}]]

Scan[checkFamily, Select[{"Sequence", "Shapes", "Geospatial"}, defaultCompiledQ]]
Print["Basic Indexes"]

(* The one-to-many cut runs last, since the RAM engine's cut is known flaky and a crash ends the script. *)
$cut = DenseInitRAM["inner", "bf16", 5]
Expect["a cut source insertion", DenseInsert[$cut, {45, 46}, $rows], Null]
$left = DenseInitRAM["inner", "bf16", 5]
$right = DenseInitRAM["inner", "bf16", 5]
Expect["a cut empties its source into its targets", {AssociationQ[DenseReshard[DenseIndexOn[$cut, $executor],
    {$cut}, {$left, $right}, "Seed" -> 7]], DenseDescribe[$cut]["Size"],
    DenseDescribe[$left]["Size"] + DenseDescribe[$right]["Size"]}, {True, 0, 2}]

ClearAll[nucleotides, $sequences, $shapes, $geospatial, $nearby, $found, $points, $stops, $plan, $loaded, $viewed,
    $nvme, $source, $gathered, $cut, $crowded, $left, $right, $arena, $local, $scanned, $index, $executor, $gpu]
DeleteFile[$checkpoint]
Print["Handles Released"]
