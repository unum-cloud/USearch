// Tests for the boundary, not for the engine behind it.
//
// File: golang/dense_index_test.go
// Author: Ash Vardanian
// Date: August 16, 2026

// The boundary is struct layouts across an anonymous union, sixteen-byte keys reinterpreted in
// place, stride arithmetic, handle ownership, and the pins and handles a deferred call keeps
// until it is final.
//
// Run under `go test -race` with `GODEBUG=cgocheck=1`, which covers the memory-safety surface
// no assertion here can reach.

package usearch

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand"
	"path/filepath"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"
)

// region: Helpers

const seed = 42

// seededRows returns deterministic unit-length rows, so inner, angular and euclidean rank
// alike and near-parallel rows stop deciding top-1 by float noise. Each value is one a bf16
// holds exactly, so a bf16 index hands back the very rows it took.
func seededRows(rows, dimensions uint) []float32 {
	generator := rand.New(rand.NewSource(seed))
	slab := make([]float32, rows*dimensions)
	for row := uint(0); row < rows; row++ {
		values := slab[row*dimensions : (row+1)*dimensions]
		magnitude := float64(0)
		for position := range values {
			values[position] = float32(generator.NormFloat64())
			magnitude += float64(values[position]) * float64(values[position])
		}
		magnitude = math.Sqrt(magnitude)
		for position := range values {
			values[position] = math.Float32frombits(uint32(bfloat16Of(values[position]/float32(magnitude))) << 16)
		}
	}
	return slab
}

// bfloat16Of rounds a value to the nearest bf16, ties to even.
func bfloat16Of(value float32) BFloat16 {
	bits := math.Float32bits(value)
	return BFloat16((bits + 0x7FFF + (bits>>16)&1) >> 16)
}

// sequentialKeys names entries one through count.
func sequentialKeys(count uint) []Key {
	keys := make([]Key, count)
	for row := uint(0); row < count; row++ {
		keys[row] = KeyFromUint64(uint64(row) + 1)
	}
	return keys
}

// keysFrom names count entries from first on.
func keysFrom(first, count uint) []Key {
	keys := make([]Key, count)
	for position := range keys {
		keys[position] = KeyFromUint64(uint64(first) + uint64(position))
	}
	return keys
}

// pool spawns the executor every fanned-out verb runs on; the engine derives none.
func pool(t *testing.T) *Executor {
	t.Helper()
	executor, err := ExecutorForRAM(&ExecutorForRAMConfig{Threads: 2})
	if err != nil {
		t.Fatalf("the executor must spawn: %v", err)
	}
	t.Cleanup(func() {
		if err := executor.Close(); err != nil {
			t.Errorf("the executor must close: %v", err)
		}
	})
	return executor
}

// newArena makes an arena for calls on executor and registers its release.
func newArena(t *testing.T, executor *Executor) *Arena {
	t.Helper()
	arena, err := NewArena(executor, ResidencyRAM)
	if err != nil {
		t.Fatalf("the arena must be made: %v", err)
	}
	t.Cleanup(func() {
		if err := arena.Close(); err != nil {
			t.Errorf("the arena must close: %v", err)
		}
	})
	return arena
}

// newIndex builds a reserved index and registers its release, skipping a quantization this
// build's USEARCH_DENSE_DTYPES left out.
func newIndex(t *testing.T, options DenseOptions, capacity uint) *DenseIndex {
	t.Helper()
	index, err := DenseInitRAM(options, nil)
	if errors.Is(err, StatusUnsupported) {
		t.Skipf("this build leaves %s out", options.Quantization)
	}
	if err != nil {
		t.Fatalf("the index must initialize: %v", err)
	}
	t.Cleanup(func() {
		if err := index.Close(); err != nil {
			t.Errorf("the index must close: %v", err)
		}
	})
	if err := index.Reserve(capacity); err != nil {
		t.Fatalf("the reservation must succeed: %v", err)
	}
	return index
}

// angularBF16 is the geometry most tests want.
func angularBF16(dimensions uint) DenseOptions {
	options := DefaultDenseOptions()
	options.Dimensions = dimensions
	return options
}

// populated fills a fresh index with unit vectors named one through count.
func populated(t *testing.T, options DenseOptions, count uint) (*DenseIndex, []Key, []float32) {
	t.Helper()
	index := newIndex(t, options, count)
	keys := sequentialKeys(count)
	slab := seededRows(count, options.Dimensions)
	if err := index.On(pool(t)).Insert(keys, RowsOf(slab, options.Dimensions), nil); err != nil {
		t.Fatalf("the batch must insert: %v", err)
	}
	return index, keys, slab
}

// searchOne runs one query and reports how many matches came back.
func searchOne(t *testing.T, index *DenseIndex, query []float32, dimensions uint) uint {
	t.Helper()
	matches, err := index.On(pool(t)).Search(RowsOf(query, dimensions), 1, newArena(t, nil), nil)
	if err != nil {
		t.Fatalf("the search must run: %v", err)
	}
	keys, _, _ := matches.Query(0)
	return uint(len(keys))
}

func nearly(left, right, tolerance float64) bool { return math.Abs(left-right) <= tolerance }

// endregion: Helpers

// region: Keys

func TestKeysRenderAndParse(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name     string
		key      Key
		rendered string
	}{
		{"nil", NilKey, "00000000-0000-0000-0000-000000000000"},
		{"integer", KeyFromUint64(42), "00000000-0000-0000-0000-00000000002a"},
		{"half word", KeyFromUint64(1 << 32), "00000000-0000-0000-0000-000100000000"},
		{"widest integer", KeyFromUint64(^uint64(0)), "00000000-0000-0000-ffff-ffffffffffff"},
		{
			"every byte",
			Key{0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff},
			"00112233-4455-6677-8899-aabbccddeeff",
		},
	}

	for _, single := range cases {
		t.Run(single.name, func(t *testing.T) {
			t.Parallel()
			if rendered := single.key.String(); rendered != single.rendered {
				t.Fatalf("rendered as %q, wanted %q", rendered, single.rendered)
			}
			if parsed, err := ParseKey(single.rendered); err != nil || parsed != single.key {
				t.Fatalf("%q parsed as %v: %v", single.rendered, parsed, err)
			}
		})
	}
}

// Dashes are cosmetic separators rather than field boundaries, and either case reads the same.
func TestKeysParseLeniently(t *testing.T) {
	t.Parallel()
	for _, text := range []string{
		"0000000000000000000000000000002a",
		"00000000-0000-0000-0000-00000000002A",
		"0-0-00000000000000000000000000002a",
	} {
		t.Run(text, func(t *testing.T) {
			t.Parallel()
			if parsed, err := ParseKey(text); err != nil || parsed != KeyFromUint64(42) {
				t.Fatalf("parsed as %v: %v", parsed, err)
			}
		})
	}
}

func TestKeysRejectMalformedRenderings(t *testing.T) {
	t.Parallel()
	cases := []struct{ name, text string }{
		{"empty", ""},
		{"far too short", "abc"},
		{"one digit short", "00000000-0000-0000-0000-00000000002"},
		{"one digit long", "00000000-0000-0000-0000-00000000002ab"},
		{"not hexadecimal", "00000000-0000-0000-0000-00000000002g"},
	}

	for _, single := range cases {
		t.Run(single.name, func(t *testing.T) {
			t.Parallel()
			if key, err := ParseKey(single.text); !errors.Is(err, StatusMalformed) || key != NilKey {
				t.Errorf("reported %v and %v", err, key)
			}
		})
	}
}

func TestKeysHoldTheirIntegerIdentity(t *testing.T) {
	t.Parallel()
	for _, value := range []uint64{0, 42, 1 << 32, ^uint64(0)} {
		recovered, integral := KeyFromUint64(value).Uint64()
		if !integral || recovered != value {
			t.Errorf("%d recovered as %d, integral %v", value, recovered, integral)
		}
	}

	var wide Key
	wide[0] = 1
	if _, integral := wide.Uint64(); integral {
		t.Error("a key with high bytes set must report no integer identity")
	}
}

// The text interfaces are what holds a key through a JSON document.
func TestKeysCrossJSONAsTheirRendering(t *testing.T) {
	t.Parallel()
	type record struct {
		Key Key `json:"key"`
	}
	encoded, err := json.Marshal(record{Key: KeyFromUint64(42)})
	if err != nil {
		t.Fatalf("the key must marshal: %v", err)
	}
	if string(encoded) != `{"key":"00000000-0000-0000-0000-00000000002a"}` {
		t.Fatalf("the key marshalled as %s", encoded)
	}
	var decoded record
	if err := json.Unmarshal(encoded, &decoded); err != nil {
		t.Fatalf("the key must unmarshal: %v", err)
	}
	if decoded.Key != KeyFromUint64(42) {
		t.Fatalf("%s decoded as %v", encoded, decoded.Key)
	}
	if err := json.Unmarshal([]byte(`{"key":"not-a-key"}`), &decoded); !errors.Is(err, StatusMalformed) {
		t.Errorf("a malformed document reported %v", err)
	}
}

// endregion: Keys

// region: Enumerations

// The one place the Go enum values are checked against the C name tables: a renumbered constant
// reaches the library as a different kind, and is spelled wrong here and nowhere else.
func TestEnumeratorsSpellTheLibrarysNames(t *testing.T) {
	t.Parallel()
	for _, single := range []struct {
		value    interface{ String() string }
		spelling string
	}{
		{StatusDeferred, "deferred"},
		{StatusShapeMismatch, "shape-mismatch"},
		{StatusInvalidArgument, "invalid-argument"},
		{Status(4242), "unrecognized"},
		{MoodParked, "parked"},
		{MoodSpinning, "spinning"},
		{ResidencyVRAM, "vram"},
		{TraversalScan, "scan"},
		{PhaseRestitch, "restitch"},
		{RefineStalled, "stalled"},
		{LoadPathCuFile, "cufile"},
		{ShapesMetricGromovWasserstein, "gromov-wasserstein"},
		{DTypeBF16, "bf16"},
		{DTypeU1x8, "u1x8"},
		{DTypeI32, "i32"},
		{DenseMetricInner, "inner"},
		{DenseMetricJaccard, "jaccard"},
		{NVMEClassLinuxUringPassthrough, "linux-uring-passthrough"},
	} {
		if spelled := single.value.String(); spelled != single.spelling {
			t.Errorf("spelled %q, wanted %q", spelled, single.spelling)
		}
	}

	// A status is the errors.Is target every failure unwraps to.
	failure := error(fail(StatusReadOnly, "a view"))
	if !errors.Is(failure, StatusReadOnly) || errors.Is(failure, StatusIO) {
		t.Errorf("%v matched the wrong status", failure)
	}
}

// Every dense metric reads back from its own spelling, and a spelling no metric holds is refused.
func TestDenseMetricsReadBackFromTheirNames(t *testing.T) {
	t.Parallel()
	for _, metric := range []DenseMetric{DenseMetricInner, DenseMetricAngular, DenseMetricEuclidean,
		DenseMetricHamming, DenseMetricJaccard} {
		if read, err := DenseMetricFromName(metric.String()); err != nil || read != metric {
			t.Errorf("%q reads back as %v: %v", metric.String(), read, err)
		}
	}
	if _, err := DenseMetricFromName("cosine-ish"); !errors.Is(err, StatusInvalidArgument) {
		t.Errorf("a misspelled dense metric reads back with %v", err)
	}
}

// Every shared enumeration reads back from its own spelling, and one none carries is refused.
func TestEnumeratorsReadBackFromTheirNames(t *testing.T) {
	t.Parallel()
	for spelling, read := range map[string]func(string) (fmt.Stringer, error){
		StatusReadOnly.String():         func(name string) (fmt.Stringer, error) { return StatusFromName(name) },
		DTypeE4M3.String():              func(name string) (fmt.Stringer, error) { return DTypeFromName(name) },
		TraversalScan.String():          func(name string) (fmt.Stringer, error) { return TraversalFromName(name) },
		MoodSpinning.String():           func(name string) (fmt.Stringer, error) { return MoodFromName(name) },
		RefineConverged.String():        func(name string) (fmt.Stringer, error) { return RefineVerdictFromName(name) },
		PhaseGather.String():            func(name string) (fmt.Stringer, error) { return PhaseFromName(name) },
		CPUClassAppleM4.String():        func(name string) (fmt.Stringer, error) { return CPUClassFromName(name) },
		GPUClassNVIDIAHopper.String():   func(name string) (fmt.Stringer, error) { return GPUClassFromName(name) },
		NVMEClassWindowsIORing.String(): func(name string) (fmt.Stringer, error) { return NVMEClassFromName(name) },
	} {
		if value, err := read(spelling); err != nil || value.String() != spelling {
			t.Errorf("%q reads back as %v: %v", spelling, value, err)
		}
		if _, err := read(spelling + "-ish"); !errors.Is(err, StatusInvalidArgument) {
			t.Errorf("%q-ish reads back with %v", spelling, err)
		}
	}
	if vendor := GPUVendorNVIDIA.String(); vendor != "nvidia" {
		t.Fatalf("the vendor reads %q", vendor)
	}
}

// endregion: Enumerations

// region: Row Views

func TestMatrixViewsDeriveTheirShape(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name       string
		matrix     RowsView
		rows       uint
		dimensions uint
		stride     uint
		dtype      DType
	}{
		{"f32", RowsOf(make([]float32, 6*4), 4), 6, 4, 16, DTypeF32},
		{"f64", RowsOf(make([]float64, 6*4), 4), 6, 4, 32, DTypeF64},
		{"i8", RowsOf(make([]int8, 6*4), 4), 6, 4, 4, DTypeI8},
		{"bf16", RowsOf(make([]BFloat16, 6*4), 4), 6, 4, 8, DTypeBF16},
		// Sub-byte kinds count logical dimensions: sixteen bits are two bytes per row.
		{"u1x8", RowsOf(make([]U1x8Scalar, 8), 16), 4, 16, 2, DTypeU1x8},
		{"u4x2", RowsOf(make([]U4x2Scalar, 8), 4), 4, 4, 2, DTypeU4x2},
		// A pitch wider than the row - the padded layout a mapped dataset arrives in.
		{"padded", StridedRowsOf(make([]float32, 3*8), 3, 4, 8*4), 3, 4, 32, DTypeF32},
	}

	for _, single := range cases {
		t.Run(single.name, func(t *testing.T) {
			t.Parallel()
			if single.matrix.Rows() != single.rows {
				t.Errorf("counted %d rows, wanted %d", single.matrix.Rows(), single.rows)
			}
			if single.matrix.Dimensions() != single.dimensions {
				t.Errorf("reported %d dimensions, wanted %d", single.matrix.Dimensions(), single.dimensions)
			}
			if single.matrix.Stride() != single.stride {
				t.Errorf("reported a stride of %d, wanted %d", single.matrix.Stride(), single.stride)
			}
			if single.matrix.DType() != single.dtype {
				t.Errorf("reported the %v kind, wanted %v", single.matrix.DType(), single.dtype)
			}
		})
	}
}

func TestMatrixViewsRejectBadShapes(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name  string
		build func()
	}{
		{"zero width", func() { RowsOf(make([]float32, 4), 0) }},
		{"partial row", func() { RowsOf(make([]float32, 5), 4) }},
		{"split value", func() { RowsOf(make([]U1x8Scalar, 4), 4) }},
		{"stride under row", func() { StridedRowsOf(make([]float32, 8), 2, 4, 8) }},
		{"rows overrun", func() { StridedRowsOf(make([]float32, 8), 4, 4, 16) }},
	}

	for _, single := range cases {
		t.Run(single.name, func(t *testing.T) {
			t.Parallel()
			defer func() {
				if recover() == nil {
					t.Fatal("a caller's arithmetic mistake must panic")
				}
			}()
			single.build()
		})
	}
}

// endregion: Row Views

// region: Results

// An arena serves one call at a time: the next call given it lands its rows where the last ones
// were, a call contending with a deferred one holding it is refused, a closed arena is refused as
// uninitialized, and a nil one by the library.
func TestArenasServeOneCallAtATime(t *testing.T) {
	t.Parallel()
	const dimensions = 4
	index, keys, slab := populated(t, angularBF16(dimensions), 3)
	arena, other := newArena(t, nil), newArena(t, nil)

	first, err := index.Get(keys[0], DTypeF32, arena)
	if err != nil {
		t.Fatalf("the first row must come back: %v", err)
	}
	if _, err := index.Get(keys[1], DTypeF32, other); err != nil {
		t.Fatalf("another arena must serve: %v", err)
	}
	if values, err := DenseValues[float32](first); err != nil || !slices.Equal(values, slab[:dimensions]) {
		t.Fatalf("a call on another arena disturbed the view: %v, %v", values, err)
	}
	second, err := index.Get(keys[2], DTypeF32, arena)
	if err != nil {
		t.Fatalf("the rewound arena must serve: %v", err)
	}
	if first.raw.data != second.raw.data {
		t.Error("a rewound arena must land the next rows where the last ones were")
	}

	// A call holds its arena until final, so any other call contending for it is refused.
	entered, release, held := make(chan struct{}), make(chan struct{}), make(chan error, 1)
	var enter sync.Once
	go func() {
		matches, err := index.Search(RowsOf(slab[:dimensions], dimensions), 2, arena,
			&DenseSearchConfig{Predicate: Predicate(func(Key) bool { enter.Do(func() { close(entered) }); <-release; return true })})
		if err == nil {
			if found, _, _ := matches.Query(0); len(found) != 2 {
				err = fmt.Errorf("the holding call's view read %d matches", len(found))
			}
		}
		held <- err
	}()
	<-entered // the predicate runs only once the body has claimed the arena
	if _, err := index.Get(keys[0], DTypeF32, arena); !errors.Is(err, StatusContended) {
		t.Errorf("a call on a held arena reported %v", err)
	}
	refused, err := index.Deferred(pool(t)).Get(keys[0], DTypeF32, arena)
	if err == nil {
		_, err = refused.Wait()
	}
	if !errors.Is(err, StatusContended) {
		t.Errorf("a deferred call on a held arena reported %v", err)
	}
	close(release)
	if err := <-held; err != nil {
		t.Fatalf("the holding call must succeed: %v", err)
	}

	if err := arena.Close(); err != nil {
		t.Fatalf("the arena must close: %v", err)
	}
	if _, err := index.Get(keys[0], DTypeF32, arena); !errors.Is(err, StatusUninitialized) {
		t.Errorf("a closed arena served with %v", err)
	}
	if _, err := DenseValues[float32](second); !errors.Is(err, StatusUninitialized) {
		t.Errorf("a closed arena let a result read with %v", err)
	}
	if residency := arena.Residency(); residency != ResidencyRAM {
		t.Errorf("a closed arena names the residency %v", residency)
	}
	if _, err := index.Get(keys[0], DTypeF32, nil); !errors.Is(err, StatusUninitialized) {
		t.Errorf("a nil arena served with %v", err)
	}
	if residency := (*Arena)(nil).Residency(); residency != 0 {
		t.Errorf("a nil arena names the residency %v", residency)
	}
	if residency := other.Residency(); residency != ResidencyRAM {
		t.Errorf("a host arena names the residency %v", residency)
	}
}

// An export takes memory the host may not read, but never a result a later call overwrote.
func TestExportsRefuseOverwrittenResults(t *testing.T) {
	t.Parallel()
	const dimensions = 8
	options := angularBF16(dimensions)
	options.Metric = DenseMetricInner
	index, keys, slab := populated(t, options, 6)
	cursor, err := index.Cursor()
	if err != nil {
		t.Fatalf("the cursor must open: %v", err)
	}
	defer cursor.Close()
	arena := newArena(t, nil)
	var schema ArrowSchema
	var array ArrowDeviceArray

	links, err := cursor.NextLinks(2, arena)
	if err != nil {
		t.Fatalf("the cursor must pull: %v", err)
	}
	products, err := index.Multiply(RowsOf(slab[:dimensions], dimensions), arena, &DenseMultiplyConfig{Wanted: 2})
	if err != nil {
		t.Fatalf("the product must resolve: %v", err)
	}
	rows, err := index.Get(keys[0], DTypeF32, arena)
	if err != nil {
		t.Fatalf("the row must read: %v", err)
	}
	// Arrow numbers CUDA's memory 2, which stands in for a device this machine may lack.
	readable := arena.deviceType
	arena.deviceType = 2
	if _, err := DenseValues[float32](rows); !errors.Is(err, StatusDevice) {
		t.Errorf("a host read of device memory answered %v", err)
	}
	if err := RowsViewToArrow(rows, &schema, &array); err != nil {
		t.Errorf("device memory must export: %v", err)
	}
	array.Release()
	schema.Release()
	arena.deviceType = readable

	if _, err := index.Get(keys[1], DTypeF32, arena); err != nil {
		t.Fatalf("the exported arena must serve again: %v", err)
	}
	for name, err := range map[string]error{
		"keys":    KeysViewToArrow(links.KeysView(), &schema, &array),
		"rows":    RowsViewToArrow(rows, &schema, &array),
		"tape":    TapeViewToArrow(Tape{arena: rows.arena}, &schema, &array),
		"links":   KeysTapeViewToArrow(links, &schema, &array),
		"matches": MatchesTapeViewToArrow(products, &schema, &array),
	} {
		if !errors.Is(err, StatusContended) {
			t.Errorf("overwritten %s exported with %v", name, err)
		}
	}
}

// A host read of memory the host may not read is refused before any view is made, while Apple's
// shared memory stays readable.
func TestHostReadsOfDeviceMemoryAreRefused(t *testing.T) {
	t.Parallel()
	// Arrow numbers CUDA's memory 2 and ROCm's 10, CUDA's page-locked memory 3 and Metal's 8.
	for deviceType, readable := range map[int32]bool{2: false, 3: true, 8: true, 10: false} {
		if err := (&Arena{deviceType: deviceType}).host(); errors.Is(err, StatusDevice) == readable {
			t.Errorf("a host read of device type %d answered %v", deviceType, err)
		}
	}

	executor, err := ExecutorForVRAM(&ExecutorForVRAMConfig{Devices: []int32{0}})
	if err != nil {
		t.Skipf("no GPU device: %v", err)
	}
	defer executor.Close()
	arena, err := NewArena(executor, ResidencyVRAM)
	if err != nil {
		t.Fatalf("the GPU arena must open: %v", err)
	}
	defer arena.Close()
	if arena.host() == nil {
		t.Skip("this GPU's arena is memory the host may read")
	}
	if _, _, err := (MatchesView{arena: arenaWrite{arena: arena}}).Query(0); !errors.Is(err, StatusDevice) {
		t.Errorf("a host read of device matches answered %v", err)
	}
	if _, err := (Monolith{arena: arenaWrite{arena: arena}}).Bytes(); !errors.Is(err, StatusDevice) {
		t.Errorf("a host read of a device monolith answered %v", err)
	}
}

// A GPU executor's outputs land on the side its arena names, page-locked memory reading here and
// device memory refusing to, and a host executor has only the one side.
func TestGPUArenasLiveWhereTheirResidencySays(t *testing.T) {
	t.Parallel()
	if _, err := NewArena(nil, ResidencyVRAM); !errors.Is(err, StatusDevice) {
		t.Errorf("a VRAM arena without a GPU executor opened with %v", err)
	}
	executor, err := ExecutorForVRAM(&ExecutorForVRAMConfig{Devices: []int32{0}})
	if err != nil {
		t.Skipf("no GPU device: %v", err)
	}
	defer executor.Close()
	if residency := executor.Residency(); residency != ResidencyVRAM {
		t.Errorf("a GPU executor computes in %v", residency)
	}
	stranger, err := ExecutorForVRAM(&ExecutorForVRAMConfig{Devices: []int32{0}})
	if err != nil {
		t.Fatalf("a second executor must open: %v", err)
	}
	defer stranger.Close()
	index, err := DenseInitVRAM(angularBF16(2), []int32{0})
	if err != nil {
		t.Skipf("no VRAM index: %v", err)
	}
	defer index.Close()
	keys, rows := []Key{KeyFromUint64(1), KeyFromUint64(2)}, RowsOf([]float32{1, 0, 0, 1}, 2)
	if err := index.On(executor).Insert(keys, rows, nil); err != nil {
		t.Fatalf("the batch must insert: %v", err)
	}
	for _, residency := range []Residency{ResidencyRAM, ResidencyVRAM} {
		arena, err := NewArena(executor, residency)
		if err != nil {
			t.Fatalf("the arena must open: %v", err)
		}
		defer arena.Close()
		if arena.Residency() != residency {
			t.Errorf("the arena names the residency %v, not %v", arena.Residency(), residency)
		}
		if _, err := index.On(stranger).Search(rows, 1, arena, nil); !errors.Is(err, StatusDevice) {
			t.Errorf("another executor filled the arena with %v", err)
		}
		matches, err := index.On(executor).Search(rows, 1, arena, nil)
		if err != nil {
			t.Fatalf("the search must succeed: %v", err)
		}
		found, _, err := matches.Query(1)
		if arena.host() != nil {
			if !errors.Is(err, StatusDevice) {
				t.Errorf("a host read of device matches answered %v", err)
			}
		} else if err != nil || found[0] != keys[1] {
			t.Errorf("the second row found %v: %v", found, err)
		}
	}
}

// endregion: Results

// region: Lifecycle

func TestClosingTwiceIsHarmless(t *testing.T) {
	t.Parallel()
	index, err := DenseInitRAM(angularBF16(16), nil)
	if err != nil {
		t.Fatalf("the index must initialize: %v", err)
	}

	cursor, err := index.Cursor()
	if err != nil {
		t.Fatalf("the cursor must open: %v", err)
	}
	defer cursor.Close()
	arena, err := NewArena(nil, ResidencyRAM)
	if err != nil {
		t.Fatalf("the arena must open: %v", err)
	}
	defer arena.Close()
	if err := index.Close(); err != nil {
		t.Fatalf("the first close must succeed: %v", err)
	}
	if err := index.Close(); err != nil {
		t.Fatalf("the second close must be a no-op: %v", err)
	}
	if _, err := index.Describe(); !errors.Is(err, StatusUninitialized) {
		t.Errorf("a closed index reported %v", err)
	}
	if _, err := cursor.NextKeys(1, arena); !errors.Is(err, StatusUninitialized) {
		t.Errorf("a cursor made before the close pulled with %v", err)
	}
}

// A deferred close reaches the nil a refused constructor or verb answers, and handles never opened.
func TestClosingNothingDoesNothing(t *testing.T) {
	t.Parallel()
	for _, nothing := range []io.Closer{
		(*Executor)(nil), (*Arena)(nil), (*Deferred[uint])(nil), (*DenseSearchStream)(nil),
		(*DenseIndex)(nil), (*SequenceIndex)(nil), (*ShapesIndex)(nil), (*GeospatialIndex)(nil),
		(*DenseCursor)(nil), (*SequenceCursor)(nil), (*ShapesCursor)(nil), (*GeospatialCursor)(nil),
		new(Executor), new(Arena), new(Deferred[uint]), new(DenseSearchStream),
		new(DenseIndex), new(SequenceIndex), new(ShapesIndex), new(GeospatialIndex),
		new(DenseCursor), new(SequenceCursor), new(ShapesCursor), new(GeospatialCursor),
	} {
		if err := nothing.Close(); err != nil {
			t.Errorf("closing a missing %T answers %v", nothing, err)
		}
	}
}

// One constructor per residency, each reading only what its own hardware has - the VRAM one drives
// a stream per device from the calling thread and takes no thread count.
//
// Whether a build holds the accelerator and block backends decides the outcome, so what is
// asserted is the invariant either way: a constructor hands back an executor or a failure, never
// both and never neither.
func TestExecutorConstructorsTakeOnlyWhatTheirResidencyHas(t *testing.T) {
	t.Parallel()
	memory, err := ExecutorForRAM(&ExecutorForRAMConfig{Threads: 2})
	if err != nil {
		t.Fatalf("the RAM executor must spawn: %v", err)
	}
	defer memory.Close()

	devices, err := ExecutorForVRAM(nil)
	if (devices == nil) == (err == nil) {
		t.Errorf("the VRAM constructor answered with %v and %v", devices, err)
	}
	devices.Close()

	drives, err := ExecutorForNVME(&ExecutorForNVMEConfig{Threads: 2})
	if (drives == nil) == (err == nil) {
		t.Errorf("the NVMe constructor answered with %v and %v", drives, err)
	}
	drives.Close()

	if _, err := ExecutorForVRAM(&ExecutorForVRAMConfig{Devices: []int32{0}, Streams: make([]unsafe.Pointer, 2)}); !errors.Is(err, StatusShapeMismatch) {
		t.Errorf("a stream list of the wrong length reported %v", err)
	}
	// The stub has no NVMe residency, so it refuses before looking for the file.
	if _, err := DenseViewNVME(filepath.Join(t.TempDir(), "absent.safegraphs"), nil); !errors.Is(err, StatusIO) &&
		!errors.Is(err, StatusUnsupported) {
		t.Errorf("an NVMe view of an absent checkpoint reported %v", err)
	}
}

// An index never lands on a GPU nobody named, whether it starts empty or from a checkpoint.
func TestVRAMIndexesNameTheirGPUs(t *testing.T) {
	t.Parallel()
	index, _, _ := populated(t, angularBF16(4), 2)
	monolith, err := index.SaveBuffer(newArena(t, nil), nil)
	if err != nil {
		t.Fatalf("the index must save: %v", err)
	}
	buffer, err := monolith.Bytes()
	if err != nil {
		t.Fatalf("the monolith must read: %v", err)
	}
	for name, construct := range map[string]func() (*DenseIndex, error){
		"initialized": func() (*DenseIndex, error) { return DenseInitVRAM(angularBF16(4), nil) },
		"loaded":      func() (*DenseIndex, error) { return DenseLoadVRAMBuffer(buffer, nil, nil) },
	} {
		if _, err := construct(); !errors.Is(err, StatusInvalidArgument) {
			t.Errorf("an index %s without a GPU reported %v", name, err)
		}
	}
}

// An executor outlives no verb that names it, so every door refuses a closed one rather than
// handing the library a dangling handle, while a nil one runs the call on the calling goroutine.
func TestExecutorRefusesUseAfterClose(t *testing.T) {
	t.Parallel()
	index := newIndex(t, angularBF16(4), 4)
	executor, err := ExecutorForRAM(&ExecutorForRAMConfig{Threads: 2})
	if err != nil {
		t.Fatalf("the executor must spawn: %v", err)
	}
	if err := executor.Drain(MoodSpinning); err != nil {
		t.Fatalf("a live executor must drain: %v", err)
	}

	if err := executor.Close(); err != nil {
		t.Fatalf("the first release must succeed: %v", err)
	}
	if err := executor.Close(); err != nil {
		t.Fatalf("the second release must be a no-op: %v", err)
	}
	if residency := executor.Residency(); residency != ResidencyRAM {
		t.Errorf("a released executor computes in %v", residency)
	}
	if residency := (*Executor)(nil).Residency(); residency != ResidencyRAM {
		t.Errorf("a nil executor computes in %v", residency)
	}
	if err := executor.Drain(MoodParked); !errors.Is(err, StatusUninitialized) {
		t.Errorf("a released executor drained with %v", err)
	}

	slab := seededRows(1, 4)
	if err := index.On(executor).Insert(sequentialKeys(1), RowsOf(slab, 4), nil); !errors.Is(err, StatusUninitialized) {
		t.Errorf("a released executor inserted with %v", err)
	}
	if _, err := index.On(executor).Get(KeyFromUint64(1), DTypeF64, newArena(t, nil)); !errors.Is(err, StatusUninitialized) {
		t.Errorf("a released executor exported with %v", err)
	}
	if _, err := DenseLoadRAM("index.safegraphs", &DenseLoadRAMConfig{Executor: executor}); !errors.Is(err, StatusUninitialized) {
		t.Errorf("a released executor loaded with %v", err)
	}
	if _, err := NewArena(executor, ResidencyRAM); !errors.Is(err, StatusUninitialized) {
		t.Errorf("a released executor made an arena with %v", err)
	}
	if err := index.Insert(sequentialKeys(1), RowsOf(slab, 4), nil); err != nil {
		t.Errorf("the index must insert on the calling goroutine: %v", err)
	}
}

// endregion: Lifecycle

// region: Ingest & Retrieval

// The bytes that come back are what proves every stride, dtype, and base pointer right;
// a count alone would pass with all three wrong.
func TestInsertsAndGetsVectorsIntact(t *testing.T) {
	t.Parallel()
	const dimensions = 8
	index, keys, slab := populated(t, angularBF16(dimensions), 4)

	// A padded pitch is the layout a mapped dataset arrives in; the rows come back packed.
	const pitch = 16
	padded := make([]float32, pitch)
	copy(padded, slab[2*dimensions:3*dimensions])
	if err := index.Insert([]Key{keys[1]}, StridedRowsOf(padded, 1, dimensions, pitch*4), nil); err != nil {
		t.Fatalf("a padded row must insert: %v", err)
	}
	if counted, err := index.Count(keys[1]); err != nil || counted != 2 {
		t.Fatalf("the probe counted %d entries: %v", counted, err)
	}
	if held, err := index.Contains(KeyFromUint64(999)); err != nil || held {
		t.Fatalf("an absent key reported %v: %v", held, err)
	}
	arena := newArena(t, nil)
	vectors, err := index.On(pool(t)).Get(keys[1], DTypeF32, arena)
	if err != nil {
		t.Fatalf("the rows must come back: %v", err)
	}
	if vectors.Rows() != 2 || vectors.Stride() != dimensions*4 || vectors.Columns() != dimensions || vectors.DType() != DTypeF32 {
		t.Fatalf("the key exported %d rows of %d at a stride of %d", vectors.Rows(), vectors.Columns(), vectors.Stride())
	}
	restored, err := DenseValues[float32](vectors)
	if err != nil {
		t.Fatalf("the rows must read: %v", err)
	}
	expected := append(slices.Clone(slab[dimensions:2*dimensions]), padded[:dimensions]...)
	for position, value := range restored {
		if !nearly(float64(value), float64(expected[position]), 1e-6) {
			t.Fatalf("value %d came back as %v, not %v", position, value, expected[position])
		}
	}
	if _, err := DenseValues[float64](vectors); !errors.Is(err, StatusInvalidArgument) {
		t.Errorf("rows read as another dtype reported %v", err)
	}

	// Sub-byte kinds export at the stride the library reports, not one this side derives.
	packed, err := index.Get(keys[0], DTypeU1x8, arena)
	if err != nil || packed.Rows() != 1 || packed.Stride() != dimensions/8 {
		t.Fatalf("a packed export spans %d rows at a stride of %d: %v", packed.Rows(), packed.Stride(), err)
	}
	if values, err := DenseValues[U1x8Scalar](packed); err != nil || len(values) != 1 {
		t.Fatalf("a packed export read %d values: %v", len(values), err)
	}

	absent, err := index.Get(KeyFromUint64(999), DTypeF32, arena)
	if err != nil || absent.Rows() != 0 {
		t.Fatalf("an absent key exported %d rows: %v", absent.Rows(), err)
	}
	if values, err := DenseValues[float32](absent); err != nil || len(values) != 0 {
		t.Fatalf("an absent key read %d values: %v", len(values), err)
	}
}

// Products land ragged, so the offsets the library writes beside them are what split them by left row.
func TestMultiplyLandsEveryRowsPairs(t *testing.T) {
	t.Parallel()
	const dimensions = 8
	options := angularBF16(dimensions)
	options.Metric = DenseMetricInner
	index, _, slab := populated(t, options, 16)
	arena := newArena(t, nil)

	var stats TraversalStats
	products, err := index.On(pool(t)).Multiply(RowsOf(slab[:3*dimensions], dimensions), arena,
		&DenseMultiplyConfig{Wanted: 4, Stats: &stats})
	if err != nil {
		t.Fatalf("the product must resolve: %v", err)
	}
	if products.Queries() != 3 || products.Required() < 3*4 {
		t.Fatalf("the product spans %d rows of %d pairs", products.Queries(), products.Required())
	}
	for row := uint(0); row < products.Queries(); row++ {
		if keys, scores, _ := products.Query(row); len(keys) != 4 || len(scores) != 4 {
			t.Errorf("row %d kept %d pairs", row, len(keys))
		}
	}

	angular, _, _ := populated(t, angularBF16(dimensions), 4)
	failed, err := angular.Multiply(RowsOf(slab[:dimensions], dimensions), arena, nil)
	if !errors.Is(err, StatusConfigMismatch) {
		t.Errorf("a product over distances reported %v", err)
	}
	if failed.Queries() != 0 {
		t.Errorf("a failed product spans %d rows", failed.Queries())
	}
}

// A cursor takes the row width from the index, so the rows it lands must be the ones inserted, in
// the dtype the caller asked for.
func TestCursorsWalkEveryEntryOnce(t *testing.T) {
	t.Parallel()
	const dimensions = 4
	const count = 5
	index, keys, _ := populated(t, angularBF16(dimensions), count)
	arena := newArena(t, nil)

	executor := pool(t)
	cursor, err := index.Cursor()
	if err != nil {
		t.Fatalf("the cursor must open: %v", err)
	}
	defer cursor.Close()
	walked, linked := make([]Key, 0, count), 0
	for {
		batch, err := cursor.On(executor).NextLinks(2, arena)
		if err != nil {
			t.Fatalf("the cursor must pull: %v", err)
		}
		if batch.Written() == 0 {
			break
		}
		pulled, err := batch.Keys()
		if err != nil {
			t.Fatalf("the batch must read: %v", err)
		}
		for entry := range pulled {
			links, err := batch.Links(uint(entry))
			if err != nil {
				t.Fatalf("the links must read: %v", err)
			}
			linked += len(links)
		}
		walked = append(walked, pulled...)
	}
	if !slices.Equal(walked, keys) || linked == 0 {
		t.Fatalf("the cursor walked %v over %d links", walked, linked)
	}

	keysOnly, err := index.Cursor()
	if err != nil {
		t.Fatalf("a keys-only cursor must open: %v", err)
	}
	defer keysOnly.Close()
	batch, err := keysOnly.NextKeys(count+1, arena)
	if err != nil || batch.Written() != count {
		t.Errorf("a keys-only pull wrote %d keys: %v", batch.Written(), err)
	}
	if links, err := batch.Links(0); links != nil || err != nil {
		t.Errorf("a keys-only pull answered links %v: %v", links, err)
	}
	if err := keysOnly.Close(); err != nil {
		t.Fatalf("the cursor must close: %v", err)
	}
	if _, err := keysOnly.NextKeys(2, arena); !errors.Is(err, StatusUninitialized) {
		t.Errorf("a closed cursor pulled with %v", err)
	}
}

// A stream pulls one query of a search at a time, so its first pull is the nearest match.
func TestADroppedCallSettlesAfterItsArenaClosed(t *testing.T) {
	t.Parallel()
	const dimensions = 8
	index, _, slab := populated(t, angularBF16(dimensions), 6)
	executor := pool(t)
	arena := newArena(t, executor)
	if _, err := index.Deferred(executor).Search(RowsOf(slab[:dimensions], dimensions), 2, arena, nil); err != nil {
		t.Fatalf("the deferred search must submit: %v", err)
	}
	if err := arena.Close(); err != nil {
		t.Fatalf("the arena must close: %v", err)
	}
	runtime.GC()
	runtime.GC()
}

func TestALaterCallEndsEarlierResults(t *testing.T) {
	t.Parallel()
	const dimensions = 8
	index, _, slab := populated(t, angularBF16(dimensions), 6)
	arena := newArena(t, nil)
	first, err := index.Search(RowsOf(slab[:dimensions], dimensions), 2, arena, nil)
	if err != nil {
		t.Fatalf("the first search must run: %v", err)
	}
	if _, _, err := first.Query(0); err != nil {
		t.Fatalf("a result reads while its call is the latest: %v", err)
	}
	if _, err := index.Search(RowsOf(slab[:dimensions], dimensions), 2, arena, nil); err != nil {
		t.Fatalf("the second search must run: %v", err)
	}
	if _, _, err := first.Query(0); !errors.Is(err, StatusContended) {
		t.Errorf("a result read after a later call answered %v", err)
	}
}

func TestSearchStreamsYieldNearestFirst(t *testing.T) {
	t.Parallel()
	const dimensions = 8
	index, keys, slab := populated(t, angularBF16(dimensions), 6)
	arena := newArena(t, nil)

	if _, err := index.SearchStream(RowsOf(slab[:2*dimensions], dimensions), nil); !errors.Is(err, StatusShapeMismatch) {
		t.Errorf("a two-row stream opened with %v", err)
	}
	stream, err := index.SearchStream(RowsOf(slab[:dimensions], dimensions), nil)
	if errors.Is(err, StatusUnsupported) {
		t.Skip("this build streams no residency")
	}
	if err != nil {
		t.Fatalf("the stream must open: %v", err)
	}
	defer stream.Close()
	total := 0
	for {
		matches, err := stream.Next(4, arena)
		if err != nil {
			t.Fatalf("the stream must pull: %v", err)
		}
		found, _, _ := matches.Query(0)
		if len(found) == 0 {
			break
		}
		if total == 0 && found[0] != keys[0] {
			t.Errorf("the stream opened with %v", found[0])
		}
		total += len(found)
	}
	if total != 6 {
		t.Errorf("the stream yielded %d of 6 entries", total)
	}
}

// endregion: Ingest & Retrieval

// region: Shape Rejection

// The keys-to-rows, documents-to-rows and state-to-queries guards are this binding's, since each
// call has one count and C pointers hold no lengths; widths cross untouched and come back refused
// by the library.
func TestRejectsMalformedShapes(t *testing.T) {
	t.Parallel()
	const dimensions = 8
	options := angularBF16(dimensions)
	options.Metric = DenseMetricInner
	index, _, slab := populated(t, options, 4)
	on := index.On(pool(t))
	arena := newArena(t, nil)
	queries := RowsOf(slab[:2*dimensions], dimensions)
	narrow := make([]float32, dimensions/2)

	cases := []struct {
		name string
		run  func() error
	}{
		{"more rows than keys", func() error {
			return on.Insert(sequentialKeys(1), RowsOf(slab, dimensions), nil)
		}},
		{"rows of the wrong width", func() error {
			return on.Insert(sequentialKeys(1), RowsOf(narrow, dimensions/2), nil)
		}},
		{"queries of the wrong width", func() error {
			_, err := on.Search(RowsOf(narrow, dimensions/2), 4, arena, nil)
			return err
		}},
		{"queries that do not divide into documents", func() error {
			_, err := on.Maxsim(queries, 3, 4, arena, nil)
			return err
		}},
		{"documents of no rows", func() error {
			_, err := on.Maxsim(queries, 0, 4, arena, nil)
			return err
		}},
	}

	for _, single := range cases {
		t.Run(single.name, func(t *testing.T) {
			if err := single.run(); !errors.Is(err, StatusShapeMismatch) {
				t.Errorf("reported %v", err)
			}
		})
	}
}

// endregion: Shape Rejection

// region: Search

// A batch is where the output row pitch earns its keep: every query's slice must land in its own
// row, and the three positional size_t fields of the telemetry must land in theirs.
func TestBatchSearchFillsEveryQuery(t *testing.T) {
	t.Parallel()
	const (
		dimensions = 64
		count      = 256
		queries    = 8
		wanted     = 5
	)
	index, _, slab := populated(t, angularBF16(dimensions), count)

	var stats TraversalStats
	outputs, err := index.On(pool(t)).Search(RowsOf(slab[:queries*dimensions], dimensions), wanted, newArena(t, nil),
		&DenseSearchConfig{Stats: &stats})
	if err != nil {
		t.Fatalf("the batch must resolve: %v", err)
	}
	if outputs.Queries() != queries || outputs.Columns() != wanted {
		t.Fatalf("the outputs describe %d queries of %d", outputs.Queries(), outputs.Columns())
	}
	for query := uint(0); query < queries; query++ {
		found, distances, _ := outputs.Query(query)
		if uint(len(found)) != wanted || uint(len(distances)) != wanted {
			t.Fatalf("query %d reported %d of %d matches", query, len(found), wanted)
		}
		if found[0] != KeyFromUint64(uint64(query)+1) {
			t.Errorf("query %d found %v nearest", query, found[0])
		}
	}

	// A zero wanted lands the counts alone, so a query reads empty rather than through absent keys.
	none, err := index.Search(RowsOf(slab[:queries*dimensions], dimensions), 0, newArena(t, nil), nil)
	if err != nil {
		t.Fatalf("a search wanting nothing reported %v", err)
	}
	if found, distances, _ := none.Query(queries - 1); len(found) != 0 || len(distances) != 0 {
		t.Errorf("a search wanting nothing found %d matches", len(found))
	}

	// Three positional size_t fields, so a swap in the C struct would go unseen otherwise.
	if stats.VisitedMembers == 0 || stats.ComputedDistances == 0 {
		t.Errorf("the traversal reported %+v", stats)
	}
	total := stats
	total.Accumulate(stats)
	if total.VisitedMembers != 2*stats.VisitedMembers || total.ComputedDistances != 2*stats.ComputedDistances ||
		total.Restarts != 2*stats.Restarts {
		t.Errorf("accumulating %+v gave %+v", stats, total)
	}
}

// The predicate crosses as a cgo handle and runs on the library's worker threads - the most
// dangerous construct in the package.
func TestSearchAdmitsOnlyApprovedKeys(t *testing.T) {
	t.Parallel()
	const dimensions = 32
	index, _, slab := populated(t, angularBF16(dimensions), 128)
	queries := RowsOf(slab[:3*dimensions], dimensions)
	on := index.On(pool(t))
	arena := newArena(t, nil)

	even := func(key Key) bool {
		value, integral := key.Uint64()
		return integral && value%2 == 0
	}
	evenBatch := func(keys []Key, admissions []Admission) {
		for index, key := range keys {
			if even(key) {
				admissions[index] = Admit
			}
		}
	}
	for name, admitter := range map[string]Admitter{
		"per key":     Predicate(even),
		"batch":       BatchPredicate(evenBatch),
		"cheap batch": CheapBatchPredicate(evenBatch),
	} {
		admitted, err := on.Search(queries, 10, arena, &DenseSearchConfig{ExpansionFactor: 64, Predicate: admitter})
		if err != nil {
			t.Fatalf("the %s filtered batch must resolve: %v", name, err)
		}
		seen := 0
		for query := uint(0); query < 3; query++ {
			found, _, _ := admitted.Query(query)
			for _, key := range found {
				if !even(key) {
					t.Fatalf("the %s filter's query %d admitted %v", name, query, key)
				}
				seen++
			}
		}
		if seen == 0 {
			t.Fatalf("the %s filter admitted nothing at all", name)
		}
	}

	// Admitting nothing is a result, not a failure, and admissions start rejected, so a handler that
	// answers nothing admits nothing.
	for name, admitter := range map[string]Admitter{
		"rejecting": Predicate(func(Key) bool { return false }),
		"silent":    BatchPredicate(func([]Key, []Admission) {}),
	} {
		rejected, err := on.Search(queries, 10, arena, &DenseSearchConfig{Predicate: admitter})
		if err != nil {
			t.Fatalf("a %s filter must still resolve: %v", name, err)
		}
		for query := uint(0); query < 3; query++ {
			if found, _, _ := rejected.Query(query); len(found) != 0 {
				t.Fatalf("a %s filter admitted %d matches", name, len(found))
			}
		}
	}

}

// A handler is called with growing counts and stops the call at the first false, under the status
// a stop reports.
func TestProgressHandlersReportAndStop(t *testing.T) {
	t.Parallel()
	const dimensions = 8
	index, _, slab := populated(t, angularBF16(dimensions), 32)
	queries := RowsOf(slab[:4*dimensions], dimensions)
	arena := newArena(t, nil)

	var reports atomic.Uint64
	reporting := func(completed, total uint) bool {
		reports.Add(1)
		return completed <= total
	}
	if _, err := index.Search(queries, 3, arena, &DenseSearchConfig{Progress: reporting}); err != nil {
		t.Fatalf("a reporting search must resolve: %v", err)
	}
	if reports.Load() == 0 {
		t.Error("the handler was never called")
	}
	stopping := func(uint, uint) bool { return false }
	if _, err := index.Search(queries, 3, arena, &DenseSearchConfig{Progress: stopping}); !errors.Is(err, StatusCancelled) {
		t.Errorf("a stopping handler reported %v", err)
	}
}

// A scan scores every entry exactly, so each vector queried against its own index finds itself first.
func TestScanFindsEveryRowItself(t *testing.T) {
	t.Parallel()
	const dimensions = 16
	const count = 64
	index, keys, slab := populated(t, angularBF16(dimensions), count)
	outputs, err := index.On(pool(t)).Search(RowsOf(slab, dimensions), 4, newArena(t, nil),
		&DenseSearchConfig{Traversal: TraversalScan})
	if err != nil {
		t.Fatalf("the scan must resolve: %v", err)
	}
	for query := uint(0); query < count; query++ {
		if found, _, _ := outputs.Query(query); len(found) == 0 || found[0] != keys[query] {
			t.Errorf("query %d found %v first", query, found)
		}
	}
}

// endregion: Search

// region: Metrics & Quantization

func TestEveryMetricAndQuantizationCrosses(t *testing.T) {
	t.Parallel()
	const dimensions = 64

	dtypes := []struct {
		metric       DenseMetric
		quantization DType
	}{
		{DenseMetricInner, DTypeBF16}, {DenseMetricEuclidean, DTypeBF16}, {DenseMetricAngular, DTypeF16},
		{DenseMetricEuclidean, DTypeE5M2}, {DenseMetricAngular, DTypeE4M3}, {DenseMetricAngular, DTypeI8}, {DenseMetricAngular, DTypeU8},
	}
	for _, single := range dtypes {
		t.Run(single.metric.String()+"/"+single.quantization.String(), func(t *testing.T) {
			options := angularBF16(dimensions)
			options.Metric = single.metric
			options.Quantization = single.quantization
			index, _, slab := populated(t, options, 32)
			if found := searchOne(t, index, slab[:dimensions], dimensions); found != 1 {
				t.Errorf("the walk reported %d matches", found)
			}
		})
	}

	// Bit-level metrics take packed rows, where a row of 64 dimensions is eight bytes.
	for _, metric := range []DenseMetric{DenseMetricHamming, DenseMetricJaccard} {
		t.Run(metric.String()+"/u1x8", func(t *testing.T) {
			options := angularBF16(dimensions)
			options.Metric = metric
			options.Quantization = DTypeU1x8
			index := newIndex(t, options, 32)

			const rows = 16
			generator := rand.New(rand.NewSource(seed))
			packed := make([]U1x8Scalar, rows*dimensions/8)
			for position := range packed {
				packed[position] = U1x8Scalar(generator.Intn(256))
			}
			if err := index.Insert(sequentialKeys(rows), RowsOf(packed, dimensions), nil); err != nil {
				t.Fatalf("packed rows must insert: %v", err)
			}
			outputs, err := index.Search(RowsOf(packed[:dimensions/8], dimensions), 4, newArena(t, nil), nil)
			if err != nil {
				t.Fatalf("packed rows must search: %v", err)
			}
			if found, _, _ := outputs.Query(0); len(found) == 0 {
				t.Error("a packed walk reported no matches")
			}
		})
	}
}

// endregion: Metrics & Quantization

// region: Linear Algebra & Refinement

// The outputs are sized over documents rather than rows, which is the one piece of arithmetic
// this door does that the others do not.
func TestMaxsimSizesItsOutputsOverDocuments(t *testing.T) {
	t.Parallel()
	const (
		dimensions = 4
		tokens     = 2
		documents  = 3
		queries    = 2
	)
	options := angularBF16(dimensions)
	options.Metric = DenseMetricInner
	options.ValuesPerKey = tokens
	index := newIndex(t, options, documents*tokens)

	keys := make([]Key, 0, documents*tokens)
	for document := uint(0); document < documents; document++ {
		for token := uint(0); token < tokens; token++ {
			keys = append(keys, KeyFromUint64(uint64(document)))
		}
	}
	slab := seededRows(documents*tokens, dimensions)
	if err := index.Insert(keys, RowsOf(slab, dimensions), nil); err != nil {
		t.Fatalf("the token rows must insert: %v", err)
	}

	var stats TraversalStats
	outputs, err := index.On(pool(t)).Maxsim(RowsOf(slab[:queries*tokens*dimensions], dimensions), tokens, documents,
		newArena(t, nil), &DenseMaxsimConfig{Stats: &stats})
	if err != nil {
		t.Fatalf("the late interaction must resolve: %v", err)
	}
	every, err := index.On(pool(t)).Maxsim(RowsOf(slab[:queries*tokens*dimensions], dimensions), tokens, 0,
		newArena(t, nil), nil)
	if err != nil {
		t.Fatalf("the unbounded late interaction must resolve: %v", err)
	}
	for query := uint(0); query < queries; query++ {
		found, _, _ := outputs.Query(query)
		if len(found) != documents {
			t.Errorf("query %d scored %d of %d documents", query, len(found), documents)
		}
		if scored, _, _ := every.Query(query); len(scored) < len(found) {
			t.Errorf("query %d kept %d keys unbounded, below the %d of a bound", query, len(scored), len(found))
		}
	}
	if stats.ComputedDistances == 0 {
		t.Errorf("the walk reported %+v", stats)
	}
}

// A sweep reports what it did rather than a status, so a caller loops on the changes it reports,
// and an audit reports how much of the result a search reaches.
func TestRefineAndHealthReportTheirSweeps(t *testing.T) {
	t.Parallel()
	const dimensions = 8
	const count = 32
	index, _, _ := populated(t, angularBF16(dimensions), count)
	on := index.On(pool(t))

	var stats TraversalStats
	report, err := on.Refine(&DenseRefineConfig{ExpansionFactor: 64, Stats: &stats})
	if err != nil {
		t.Fatalf("the sweep must run: %v", err)
	}
	if report.Changed > report.Reselected || report.Reachability.Audited != count {
		t.Errorf("a sweep over %d nodes reported %+v", count, report)
	}
	if stats.ComputedDistances == 0 {
		t.Errorf("the round reported %+v", stats)
	}

	reachability, err := on.Health()
	if err != nil {
		t.Fatalf("the audit must run: %v", err)
	}
	if reachability.Audited != count || reachability.Reachable > reachability.Audited {
		t.Errorf("the audit reported %+v", reachability)
	}
}

// A plan keeps a stopped round live and the index closed to insertions, reports the phase each call
// stopped in, and its finish lands the whole plan's report and reopens the index. A finish refused
// while another call holds the executor leaves the plan live, and one that ran leaves it finished.
func TestRefinePlansResumeUntilFinished(t *testing.T) {
	t.Parallel()
	const dimensions = 8
	const count = 32
	index, _, slab := populated(t, angularBF16(dimensions), count)
	executor := pool(t)
	on := index.On(executor)

	var plan DenseRefinePlan
	stops := func(uint, uint) bool { return false }
	if _, err := on.Refine(&DenseRefineConfig{Plan: &plan, Progress: stops}); err != nil && !errors.Is(err, StatusCancelled) {
		t.Fatalf("the stopped round reported %v", err)
	}
	if plan.Progress.Phase == PhaseDone {
		t.Errorf("a round stopped at its first barrier reported %+v", plan.Progress)
	}
	if err := on.Insert([]Key{KeyFromUint64(999)}, RowsOf(slab[:dimensions], dimensions), nil); !errors.Is(err, StatusContended) {
		t.Errorf("an insertion beside a live plan reported %v", err)
	}
	if _, err := on.Refine(&DenseRefineConfig{Plan: &plan}); err != nil || plan.Progress.Phase != PhaseDone {
		t.Fatalf("the resumed round ended in %+v: %v", plan.Progress, err)
	}
	entered, release := make(chan struct{}), make(chan struct{})
	var enter sync.Once
	holding, err := index.Deferred(executor).Search(RowsOf(slab[:dimensions], dimensions), 2, newArena(t, executor),
		&DenseSearchConfig{Predicate: Predicate(func(Key) bool { enter.Do(func() { close(entered) }); <-release; return true })})
	if err != nil {
		t.Fatalf("the holding search must submit: %v", err)
	}
	<-entered
	if _, err := on.RefinePlanFinish(&plan); !errors.Is(err, StatusContended) {
		t.Errorf("a finish on a held executor reported %v", err)
	}
	close(release)
	if _, err := holding.Wait(); err != nil {
		t.Errorf("the holding search reported %v", err)
	}
	report, err := on.RefinePlanFinish(&plan)
	if err != nil || report.Reachability.Audited != count {
		t.Fatalf("the finished plan reported %+v: %v", report, err)
	}
	if _, err := on.RefinePlanFinish(&plan); !errors.Is(err, StatusInvalidArgument) {
		t.Errorf("a finished plan finished again with %v", err)
	}
	if err := on.Insert([]Key{KeyFromUint64(999)}, RowsOf(slab[:dimensions], dimensions), nil); err != nil {
		t.Errorf("an insertion after the finish reported %v", err)
	}
}

// collected reports whether holds comes true once the collector has dropped what nothing names.
func collected(holds func() bool) bool {
	for range 100 {
		runtime.GC()
		if holds() {
			return true
		}
		time.Sleep(time.Millisecond)
	}
	return false
}

// A copy of a plan keeps it open after the first one is dropped, and the collector frees a plan
// with its last copy, one whose opening call was dropped with it included.
func TestDroppedPlansAreCollected(t *testing.T) {
	t.Parallel()
	const dimensions = 8
	index, _, slab := populated(t, angularBF16(dimensions), 32)
	executor := pool(t)
	next := uint64(1000)
	admits := func() bool {
		next++
		return index.On(executor).Insert([]Key{KeyFromUint64(next)}, RowsOf(slab[:dimensions], dimensions), nil) == nil
	}
	stops := func(uint, uint) bool { return false }

	copied := func() DenseRefinePlan {
		first := new(DenseRefinePlan)
		if _, err := index.On(executor).Refine(&DenseRefineConfig{Plan: first, Progress: stops}); err != nil && !errors.Is(err, StatusCancelled) {
			t.Fatalf("the stopped round reported %v", err)
		}
		return *first
	}()
	if collected(admits) {
		t.Errorf("dropping one copy of a plan freed the other's")
	}
	if _, err := index.On(executor).Refine(&DenseRefineConfig{Plan: &copied}); err != nil || copied.Progress.Phase != PhaseDone {
		t.Fatalf("the copy resumed to %+v: %v", copied.Progress, err)
	}
	copied = DenseRefinePlan{}
	if !collected(admits) {
		t.Errorf("a dropped plan keeps its index closed")
	}

	func() {
		opening, err := index.Deferred(executor).Refine(&DenseRefineConfig{Plan: new(DenseRefinePlan)})
		if err != nil {
			t.Fatalf("the dropped round must submit: %v", err)
		}
		for opening.Status() == StatusDeferred {
			time.Sleep(time.Millisecond)
		}
	}()
	if !collected(admits) {
		t.Errorf("a plan dropped with the call opening it keeps its index closed")
	}
}

// A reshard plan moves every entry before its first barrier, so a stop leaves only the closing
// rounds live; a deferred call continues them, its finish lands the whole plan, and a nil or
// finished plan is the library's to refuse.
func TestReshardPlansContinueUntilFinished(t *testing.T) {
	t.Parallel()
	const dimensions = 8
	const count = 32
	index, _, _ := populated(t, angularBF16(dimensions), count)
	source, _, _ := populated(t, angularBF16(dimensions), count)
	executor := pool(t)

	var plan DenseReshardPlan
	stops := func(uint, uint) bool { return false }
	sources, targets := []*DenseIndex{index, source}, []*DenseIndex{index}
	config := &DenseReshardConfig{Plan: &plan, Progress: stops}
	if _, err := index.On(executor).Reshard(sources, targets, config); err != nil && !errors.Is(err, StatusCancelled) {
		t.Fatalf("the stopped reshard reported %v", err)
	}
	if description, err := source.Describe(); err != nil || description.Size != 0 {
		t.Errorf("a stop left the source holding %+v: %v", description, err)
	}
	continued, err := index.Deferred(executor).Reshard(nil, nil, &DenseReshardConfig{Plan: &plan})
	if err != nil {
		t.Fatalf("the continued reshard must submit: %v", err)
	}
	if _, err := continued.Wait(); err != nil || plan.Progress.Phase != PhaseDone {
		t.Fatalf("the continued reshard ended in %+v: %v", plan.Progress, err)
	}
	finished, err := index.Deferred(executor).ReshardPlanFinish(&plan)
	if err != nil {
		t.Fatalf("the finish must submit: %v", err)
	}
	report, err := finished.Wait()
	if err != nil || report.Reachability.Audited != 2*count {
		t.Fatalf("the finished plan reported %+v: %v", report, err)
	}
	if _, err := index.On(executor).ReshardPlanFinish(&plan); !errors.Is(err, StatusInvalidArgument) {
		t.Errorf("a finished plan finished again with %v", err)
	}
	if _, err := index.On(executor).ReshardPlanFinish(nil); !errors.Is(err, StatusUninitialized) {
		t.Errorf("a nil plan finished with %v", err)
	}
}

// Several sources gather into one target, itself among them, keeping their entries and ending
// empty and live; one source cuts into several targets; and a handle recuts its own shards in
// place.
func TestReshardGathersCutsAndRecuts(t *testing.T) {
	t.Parallel()
	const dimensions = 8
	const count = 32
	index, _, _ := populated(t, angularBF16(dimensions), count)
	on := index.On(pool(t))
	shards := make([]*DenseIndex, 2)
	for position := range shards {
		shard := newIndex(t, angularBF16(dimensions), 1)
		key := []Key{KeyFromUint64(uint64(position) + 1000)}
		if err := shard.Insert(key, RowsOf(seededRows(1, dimensions), dimensions), nil); err != nil {
			t.Fatalf("the shard must insert: %v", err)
		}
		shards[position] = shard
	}

	if _, err := on.Reshard(append([]*DenseIndex{index}, shards...), []*DenseIndex{index}, nil); err != nil {
		t.Fatalf("the gather must run: %v", err)
	}
	if counted, err := index.Count(KeyFromUint64(1001)); err != nil || counted != 1 {
		t.Errorf("the gathered entry counted %d with %v", counted, err)
	}
	for position, shard := range shards {
		if description, err := shard.Describe(); err != nil || description.Size != 0 {
			t.Errorf("shard %d kept %+v with %v", position, description, err)
		}
	}
	if _, err := on.Reshard([]*DenseIndex{index, index}, []*DenseIndex{index}, nil); !errors.Is(err, StatusInvalidArgument) {
		t.Errorf("a source named twice reported %v", err)
	}

	targets := []*DenseIndex{newIndex(t, angularBF16(dimensions), count+2), newIndex(t, angularBF16(dimensions), count+2)}
	if _, err := on.Reshard([]*DenseIndex{index}, targets, &DenseReshardConfig{Seed: 7}); err != nil {
		t.Fatalf("the cut must run: %v", err)
	}
	var moved uint
	for _, target := range targets {
		description, err := target.Describe()
		if err != nil {
			t.Fatalf("a target must describe: %v", err)
		}
		moved += description.Size
	}
	if description, err := index.Describe(); err != nil || description.Size != 0 || moved != count+2 {
		t.Errorf("the source kept %+v with %v, and the targets took %d of %d", description, err, moved, count+2)
	}

	recut := targets[0].On(pool(t))
	before, err := targets[0].Describe()
	if err != nil {
		t.Fatalf("the target must describe: %v", err)
	}
	if _, err := recut.Reshard(targets[:1], targets[:1], &DenseReshardConfig{MemoryDomains: []int32{}, ShardCapacity: 2 * count}); err != nil {
		t.Fatalf("the recut must run: %v", err)
	}
	if after, err := targets[0].Describe(); err != nil || after.Size != before.Size {
		t.Errorf("the recut index describes %+v rather than %d entries: %v", after, before.Size, err)
	}
}

// A lone monolith has no manifest a loaded handle could replace.
func TestLoadNVMEWantsAManifest(t *testing.T) {
	t.Parallel()
	index, _, _ := populated(t, angularBF16(8), 8)
	path := filepath.Join(t.TempDir(), "monolith.safegraphs")
	if err := index.Save(path, nil); err != nil {
		t.Fatalf("the checkpoint must write: %v", err)
	}
	drives, err := ExecutorForNVME(&ExecutorForNVMEConfig{Threads: 1})
	if err != nil {
		t.Fatalf("the NVMe executor must open: %v", err)
	}
	defer drives.Close()
	if _, err := DenseLoadNVME(path, &DenseLoadNVMEConfig{Executor: drives}); !errors.Is(err, StatusUnsupported) {
		t.Errorf("a lone monolith loaded with %v", err)
	}
}

// A sample draws held keys, each placed in three dimensions, refusing shown keys it cannot place.
func TestSampleDrawsHeldKeysWithPlaces(t *testing.T) {
	t.Parallel()
	const dimensions = 8
	const count = 32
	index, keys, _ := populated(t, angularBF16(dimensions), count)
	arena := newArena(t, nil)
	draws, err := index.Sample(8, arena, &DenseSampleConfig{Seed: 42})
	if err != nil {
		t.Fatalf("the sample must run: %v", err)
	}
	drawn, err := draws.Keys()
	if err != nil {
		t.Fatalf("the draws must read: %v", err)
	}
	if draws.Written() > 8 || uint(len(drawn)) != draws.Written() {
		t.Fatalf("the sample wrote %d keys of %d", len(drawn), draws.Written())
	}
	for _, key := range drawn {
		if !slices.Contains(keys, key) {
			t.Errorf("the sample drew %v, which the index never held", key)
		}
	}
	if draws.Written() != 0 && draws.Coordinates().Columns() != 3 {
		t.Errorf("a draw was placed in %d dimensions", draws.Coordinates().Columns())
	}
	_, err = index.Sample(8, arena, &DenseSampleConfig{Shown: keys[:1]})
	if !errors.Is(err, StatusShapeMismatch) {
		t.Errorf("shown keys without places reported %v", err)
	}
}

// endregion: Linear Algebra & Refinement

// region: Serialization

// Every option field must survive the checkpoint, not just the two a reader usually looks at.
func TestSerializationPreservesEveryOption(t *testing.T) {
	t.Parallel()
	const dimensions = 16
	options := angularBF16(dimensions)
	options.Metric = DenseMetricEuclidean
	options.Quantization = DTypeE4M3
	options.Connectivity = 32
	options.ValuesPerKey = 2

	source, keys, _ := populated(t, options, 32)
	on := source.On(pool(t))
	path := filepath.Join(t.TempDir(), "index.safegraphs")
	if err := on.Save(path, nil); err != nil {
		t.Fatalf("the checkpoint must write: %v", err)
	}

	monolith, err := on.SaveBuffer(newArena(t, nil), nil)
	if err != nil {
		t.Fatalf("the index must serialize: %v", err)
	}
	buffer, err := monolith.Bytes()
	if err != nil {
		t.Fatalf("the monolith must read: %v", err)
	}
	if len(buffer) == 0 {
		t.Fatal("the index serializes to no bytes")
	}

	for _, single := range []struct {
		name     string
		metadata func() (DenseMetadata, error)
		restore  func() (*DenseIndex, error)
	}{
		{"file",
			func() (DenseMetadata, error) { return DenseMetadataRead(path, nil) },
			func() (*DenseIndex, error) {
				return DenseLoadRAM(path, &DenseLoadRAMConfig{Executor: pool(t), MemoryDomains: []int32{0}, ValuesPerKey: 2})
			}},
		{"buffer",
			func() (DenseMetadata, error) {
				return DenseMetadataReadBuffer(buffer, &DenseMetadataReadBufferConfig{Executor: pool(t)})
			},
			func() (*DenseIndex, error) {
				return DenseLoadRAMBuffer(buffer, &DenseLoadRAMBufferConfig{Executor: pool(t), ValuesPerKey: 2})
			}},
		{"view",
			func() (DenseMetadata, error) { return DenseMetadataRead(path, nil) },
			func() (*DenseIndex, error) { return DenseViewRAM(path) }},
	} {
		t.Run(single.name, func(t *testing.T) {
			metadata, err := single.metadata()
			if err != nil {
				t.Fatalf("the metadata must read without loading: %v", err)
			}
			// The four fields a checkpoint froze, and no more: the placement and ValuesPerKey
			// are the reader's to choose.
			if metadata.Dimensions != dimensions || metadata.Metric != DenseMetricEuclidean ||
				metadata.Quantization != DTypeE4M3 || metadata.Connectivity != 32 {
				t.Errorf("the checkpoint describes %+v", metadata)
			}

			restored, err := single.restore()
			if single.name == "view" && errors.Is(err, StatusUnsupported) {
				return
			}
			if err != nil {
				t.Fatalf("the checkpoint must load: %v", err)
			}
			defer restored.Close()
			description, err := restored.Describe()
			if err != nil || description.Metadata != metadata || description.Size != 32 {
				t.Fatalf("the restored index describes %+v: %v", description, err)
			}
			if found := searchOne(t, restored, seededRows(1, dimensions), dimensions); found != 1 {
				t.Errorf("the restored index reported %d matches", found)
			}
		})
	}

	// An NVMe view resolves keys only through the key table it was opened with.
	drives, err := ExecutorForNVME(&ExecutorForNVMEConfig{Threads: 1})
	if err != nil {
		t.Fatalf("the NVMe executor must open: %v", err)
	}
	defer drives.Close()
	keyed, err := DenseViewNVME(path, &DenseViewNVMEConfig{Executor: drives, KeyTableLimit: math.MaxUint})
	if err != nil {
		t.Fatalf("the checkpoint must open on NVMe: %v", err)
	}
	defer keyed.Close()
	if count, err := keyed.On(drives).Count(keys[5]); err != nil || count != 1 {
		t.Errorf("a keyed NVMe view counted %d: %v", count, err)
	}
	keyless, err := DenseViewNVME(path, &DenseViewNVMEConfig{Executor: drives})
	if err != nil {
		t.Fatalf("the checkpoint must open on NVMe: %v", err)
	}
	defer keyless.Close()
	if _, err := keyless.On(drives).Count(keys[5]); !errors.Is(err, StatusUnsupported) {
		t.Errorf("a keyless NVMe view counted with %v", err)
	}

	viewed, err := DenseViewRAM(path)
	if errors.Is(err, StatusUnsupported) {
		return
	}
	if err != nil {
		t.Fatalf("the checkpoint must map: %v", err)
	}
	defer viewed.Close()
	if err := viewed.Reserve(64); !errors.Is(err, StatusReadOnly) {
		t.Errorf("a view reserved with %v", err)
	}
}

// endregion: Serialization

// region: Deferred Calls

// A deferred search pins its queries and uses its arena, and answers what the blocking one does
// once waited on, as many times as it is asked.
func TestDeferredSearchMatchesTheBlockingOne(t *testing.T) {
	t.Parallel()
	const dimensions = 16
	const queries = 4
	const wanted = 5
	index, _, slab := populated(t, angularBF16(dimensions), 64)
	executor := pool(t)

	queried := RowsOf(slab[:queries*dimensions], dimensions)
	call, err := index.Deferred(executor).Search(queried, wanted, newArena(t, executor), nil)
	if err != nil {
		t.Fatalf("the call must submit: %v", err)
	}
	if status := call.Status(); status != StatusDeferred && status != StatusSuccess {
		t.Fatalf("a submitted call reported %v", status)
	}
	runtime.GC() // the pins, not the variables, keep everything the library reads in place
	deferred, err := call.Wait()
	if err != nil {
		t.Fatalf("the call must succeed: %v", err)
	}
	if status := call.Status(); status != StatusSuccess {
		t.Fatalf("a waited call reported %v", status)
	}
	again, err := call.Wait()
	if err != nil || again != deferred {
		t.Fatalf("a second wait found %+v rather than %+v: %v", again, deferred, err)
	}

	blocking, err := index.Search(RowsOf(slab[:queries*dimensions], dimensions), wanted, newArena(t, nil), nil)
	if err != nil {
		t.Fatalf("the blocking search must succeed: %v", err)
	}
	for query := uint(0); query < queries; query++ {
		later, _, _ := deferred.Query(query)
		now, _, _ := blocking.Query(query)
		if len(now) != wanted || !slices.Equal(later, now) {
			t.Fatalf("query %d found %v rather than %v", query, later, now)
		}
	}
}

// A deferred call's view uses the caller's arena as a blocking one's does, so the arena
// serves the next call once the deferred one is final.
func TestDeferredViewsPointIntoTheCallersArenas(t *testing.T) {
	t.Parallel()
	const dimensions = 4
	index, keys, slab := populated(t, angularBF16(dimensions), 4)
	getting, saving, counting, describing := pool(t), pool(t), pool(t), pool(t)
	rows, bytes := newArena(t, getting), newArena(t, saving)

	found, foundErr := index.Deferred(getting).Get(keys[2], DTypeF32, rows)
	buffer, bufferErr := index.Deferred(saving).SaveBuffer(bytes, nil)
	counted, countedErr := index.Deferred(counting).Count(keys[3])
	described, describedErr := index.Deferred(describing).Describe()
	if err := errors.Join(foundErr, bufferErr, countedErr, describedErr); err != nil {
		t.Fatalf("every call must submit: %v", err)
	}

	vectors, err := found.Wait()
	if err != nil {
		t.Fatalf("the rows must come back: %v", err)
	}
	if values, err := DenseValues[float32](vectors); err != nil || !slices.Equal(values, slab[2*dimensions:3*dimensions]) {
		t.Errorf("the rows came back as %v: %v", values, err)
	}
	monolith, err := buffer.Wait()
	if err != nil {
		t.Fatalf("the monolith must come back: %v", err)
	}
	serialized, err := monolith.Bytes()
	if err != nil {
		t.Fatalf("the monolith must read: %v", err)
	}
	if metadata, err := DenseMetadataReadBuffer(serialized, nil); err != nil || metadata.Dimensions != dimensions {
		t.Errorf("the monolith describes %+v: %v", metadata, err)
	}
	if entries, err := counted.Wait(); err != nil || entries != 1 {
		t.Errorf("the count came back as %d: %v", entries, err)
	}
	if description, err := described.Wait(); err != nil || description.Size != 4 {
		t.Errorf("the description came back as %+v: %v", description, err)
	}
	if _, err := index.On(getting).Get(keys[0], DTypeF32, rows); err != nil {
		t.Fatalf("the waited call's arena must serve the next one: %v", err)
	}
}

// A deferred predicate re-enters Go from the executor's threads and admits only what it approves.
func TestDeferredPredicatesAdmitOnlyApprovedKeys(t *testing.T) {
	t.Parallel()
	const dimensions = 8
	index, _, slab := populated(t, angularBF16(dimensions), 16)
	executor := pool(t)

	var admissions atomic.Uint64
	odd := func(key Key) bool {
		admissions.Add(1)
		value, _ := key.Uint64()
		return value%2 == 1
	}
	call, err := index.Deferred(executor).Search(RowsOf(slab[:dimensions], dimensions), 4, newArena(t, executor),
		&DenseSearchConfig{Predicate: Predicate(odd)})
	if err != nil {
		t.Fatalf("the filtered call must submit: %v", err)
	}
	matches, err := call.Wait()
	if err != nil {
		t.Fatalf("the filtered call must succeed: %v", err)
	}
	if admissions.Load() == 0 {
		t.Error("the predicate never ran")
	}
	found, _, _ := matches.Query(0)
	for _, key := range found {
		if !odd(key) {
			t.Fatalf("the filter admitted %v", key)
		}
	}
}

// Close settles a call no one waits for, which still lands, and leaves alone what Wait handed out.
func TestClosedDeferredCallsStillLand(t *testing.T) {
	t.Parallel()
	const dimensions = 8
	const count = 64
	index := newIndex(t, angularBF16(dimensions), count)
	inserting, discarding, keeping := pool(t), pool(t), pool(t)
	slab := seededRows(count, dimensions)

	inserted, err := index.Deferred(inserting).Insert(sequentialKeys(count), RowsOf(slab, dimensions), nil)
	if err != nil {
		t.Fatalf("the insertion must submit: %v", err)
	}
	if err := inserted.Close(); err != nil {
		t.Fatalf("a closed call reported %v", err)
	}
	discarded, discardedErr := index.Deferred(discarding).Get(KeyFromUint64(1), DTypeF32, newArena(t, discarding))
	kept, keptErr := index.Deferred(keeping).Get(KeyFromUint64(1), DTypeF32, newArena(t, keeping))
	if err := errors.Join(discardedErr, keptErr); err != nil {
		t.Fatalf("every call must submit: %v", err)
	}
	for _, call := range []interface{ Close() error }{discarded, discarded} {
		if err := call.Close(); err != nil {
			t.Fatalf("a closed call reported %v", err)
		}
	}
	vectors, err := kept.Wait()
	if err != nil {
		t.Fatalf("the rows must come back: %v", err)
	}
	if err := kept.Close(); err != nil {
		t.Fatalf("closing a waited call reported %v", err)
	}
	if values, err := DenseValues[float32](vectors); err != nil || !slices.Equal(values, slab[:dimensions]) {
		t.Errorf("the rows came back as %v: %v", values, err)
	}
	if description, err := index.Describe(); err != nil || description.Size != count {
		t.Fatalf("the index holds %d of %d entries: %v", description.Size, count, err)
	}
}

// A refusal the binding catches comes back at submission with nothing submitted, while the
// engine's own arrives through Status and Wait.
func TestDeferredRefusalsComeBackAtSubmission(t *testing.T) {
	t.Parallel()
	const dimensions = 8
	const count = 16
	index := newIndex(t, angularBF16(dimensions), count)
	slab := seededRows(count, dimensions)

	executor, err := ExecutorForRAM(&ExecutorForRAMConfig{Threads: 1})
	if err != nil {
		t.Fatalf("the executor must spawn: %v", err)
	}
	defer executor.Close()
	on := index.Deferred(executor)
	inserted, err := on.Insert(sequentialKeys(count), RowsOf(slab, dimensions), nil)
	if err != nil {
		t.Fatalf("the first submission must succeed: %v", err)
	}
	if _, err := inserted.Wait(); err != nil {
		t.Fatalf("the first insertion must succeed: %v", err)
	}

	if refused, err := on.Insert(sequentialKeys(1), RowsOf(slab, dimensions), nil); refused != nil ||
		!errors.Is(err, StatusShapeMismatch) {
		t.Errorf("a refused submission answered %v with %v", refused, err)
	}
	if reserved, err := on.Reserve(2 * count); err != nil {
		t.Errorf("a submission after a refusal reported %v", err)
	} else if _, err := reserved.Wait(); err != nil {
		t.Errorf("a submission after a refusal finished with %v", err)
	}
	if description, err := index.Describe(); err != nil || description.Size != count {
		t.Fatalf("the index holds %d of %d entries: %v", description.Size, count, err)
	}
}

// A closed arena is refused as closed even by an executor it never served.
func TestAClosedArenaIsUninitializedOnAnyExecutor(t *testing.T) {
	arena, executor := newArena(t, nil), pool(t)
	// Any executor's handle stands in for that of a GPU this machine may lack.
	arena.vramExecutor = pool(t).handle
	if _, err := arena.serving(executor.handle); !errors.Is(err, StatusDevice) {
		t.Errorf("another executor's arena answered %v", err)
	}
	if err := arena.Close(); err != nil {
		t.Fatalf("a refused call kept the arena open: %v", err)
	}
	if _, err := arena.serving(executor.handle); !errors.Is(err, StatusUninitialized) {
		t.Errorf("a closed arena answered %v", err)
	}
}

// Two closers race two drains, which -race watches.
func TestExecutorsCloseFromAnyGoroutine(t *testing.T) {
	executor, err := ExecutorForRAM(&ExecutorForRAMConfig{Threads: 1})
	if err != nil {
		t.Fatalf("the executor must spawn: %v", err)
	}
	var racing sync.WaitGroup
	for range 2 {
		racing.Add(2)
		go func() { defer racing.Done(); _ = executor.Drain(MoodParked) }()
		go func() { defer racing.Done(); _ = executor.Close() }()
	}
	racing.Wait()
	if err := executor.Drain(MoodParked); !errors.Is(err, StatusUninitialized) {
		t.Fatalf("a closed executor drained with %v", err)
	}
}

// Nothing but the call names the index and the executor while its predicate runs the collector.
func TestBlockingCallsKeepTheirHandles(t *testing.T) {
	t.Parallel()
	const dimensions = 8
	slab, arena := seededRows(2, dimensions), newArena(t, nil)
	var dropped atomic.Uint32
	drop := func(dropped *atomic.Uint32) { dropped.Add(1) }
	on := func() DenseIndexOn {
		index, err := DenseInitRAM(angularBF16(dimensions), nil)
		if err != nil {
			t.Fatalf("the index must initialize: %v", err)
		}
		if err := index.Insert(sequentialKeys(2), RowsOf(slab, dimensions), nil); err != nil {
			t.Fatalf("the rows must insert: %v", err)
		}
		executor, err := ExecutorForRAM(&ExecutorForRAMConfig{Threads: 1})
		if err != nil {
			t.Fatalf("the executor must spawn: %v", err)
		}
		runtime.AddCleanup(index, drop, &dropped)
		runtime.AddCleanup(executor, drop, &dropped)
		return index.On(executor)
	}()
	var asked, early atomic.Uint32
	collecting := Predicate(func(Key) bool {
		for range 10 {
			runtime.GC()
			runtime.Gosched()
		}
		asked.Add(1)
		early.Store(dropped.Load())
		return true
	})
	if _, err := on.Search(RowsOf(slab[:dimensions], dimensions), 2, arena, &DenseSearchConfig{Predicate: collecting}); err != nil {
		t.Fatalf("the search must run: %v", err)
	}
	if asked.Load() == 0 || early.Load() != 0 {
		t.Fatalf("%d of the call's handles were dropped under it, asked %d times", early.Load(), asked.Load())
	}
}

// A Deferred dropped unfinished keeps everything its call reads until the call is final, and the
// collector releases it then; a refused one never existed.
func TestDroppedDeferredCallsAreReleased(t *testing.T) {
	t.Parallel()
	const dimensions = 8
	index, _, slab := populated(t, angularBF16(dimensions), 16)
	searching, inserting := pool(t), pool(t)
	arena := newArena(t, searching)

	released := make(chan struct{})
	func() {
		witness := new([4]int64)
		runtime.AddCleanup(witness, func(released chan struct{}) { close(released) }, released)
		if _, err := index.Deferred(searching).Search(RowsOf(slab[:dimensions], dimensions), 4, arena,
			&DenseSearchConfig{Predicate: Predicate(func(Key) bool { return witness[0] == 0 })}); err != nil {
			t.Errorf("the dropped call must submit: %v", err)
		}
		if _, err := index.Deferred(inserting).Insert(sequentialKeys(1), RowsOf(slab, dimensions), nil); err == nil {
			t.Error("a mismatched insertion must be refused")
		}
	}()
	runtime.GC()
	if err := searching.Drain(MoodParked); err != nil {
		t.Fatalf("the executor must drain: %v", err)
	}
	for collections := 0; collections < 1000; collections++ {
		runtime.GC()
		select {
		case <-released:
			return
		default:
			runtime.Gosched()
		}
	}
	t.Fatal("the dropped call still holds its predicate")
}

// endregion: Deferred Calls

// region: Concurrency

// This earns its keep under -race and GODEBUG=cgocheck=1, where it checks that Go pointers
// handed to C survive concurrent collection. Unlike Rust, a Go test may report from a
// goroutine, so no counters are needed.
func TestSearchesWhileInserting(t *testing.T) {
	t.Parallel()
	const (
		dimensions = 32
		seeded     = 32
		writers    = 2
		batches    = 5
		batchRows  = 8
	)

	index, _, slab := populated(t, angularBF16(dimensions), seeded)
	var writing, reading sync.WaitGroup
	done := make(chan struct{})

	for writer := 0; writer < writers; writer++ {
		writing.Add(1)
		mine := index.On(pool(t))
		go func(writer int) {
			defer writing.Done()
			for batch := 0; batch < batches; batch++ {
				keys := make([]Key, batchRows)
				for row := range keys {
					keys[row] = KeyFromUint64(uint64(1000 + (writer*batches+batch)*batchRows + row))
				}
				rows := seededRows(batchRows, dimensions)
				if err := mine.Insert(keys, RowsOf(rows, dimensions), nil); err != nil {
					t.Errorf("a concurrent batch failed: %v", err)
					return
				}
			}
		}(writer)
	}

	for reader := 0; reader < writers; reader++ {
		reading.Add(1)
		mine := index.On(pool(t))
		arena := newArena(t, nil)
		go func() {
			defer reading.Done()
			query := RowsOf(slab[:dimensions], dimensions)
			for {
				select {
				case <-done:
					return
				default:
				}
				if _, err := mine.Search(query, 10, arena, nil); err != nil {
					t.Errorf("a concurrent search failed: %v", err)
					return
				}
			}
		}()
	}

	writing.Wait()
	close(done)
	reading.Wait()

	expected := uint(seeded + writers*batches*batchRows)
	if description, err := index.Describe(); err != nil || description.Size != expected {
		t.Fatalf("the index holds %d of %d entries: %v", description.Size, expected, err)
	}
}

// endregion: Concurrency

func TestGPUDevicesAnswerToTheirNames(t *testing.T) {
	t.Parallel()
	if _, err := DeviceFromName("cuda"); !errors.Is(err, StatusInvalidArgument) {
		t.Errorf("a name without a number read with %v", err)
	}
	if _, err := DeviceFromName("cuda:4096"); !errors.Is(err, StatusDevice) {
		t.Errorf("a device no process drives read with %v", err)
	}
	devices := make([]GPUDevice, 8)
	count, err := GPUDevices(devices)
	if err != nil {
		t.Fatalf("the listing failed: %v", err)
	}
	runtimes := map[GPUVendor]string{GPUVendorNVIDIA: "cuda", GPUVendorAMD: "rocm", GPUVendorApple: "metal"}
	for position, device := range devices[:min(count, 8)] {
		named, err := DeviceFromName(fmt.Sprintf("%s:%d", runtimes[device.Vendor], device.VendorOrdinal))
		if err != nil || int(named) != position || device.Name() == "" {
			t.Errorf("device %d answered as %d with %v", position, named, err)
		}
	}
}
