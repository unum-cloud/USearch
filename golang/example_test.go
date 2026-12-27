// Examples from outside the package, as its users write them, checked where the build holds them.
//
// File: golang/example_test.go
// Author: Ash Vardanian
// Date: November 18, 2026

package usearch_test

import (
	"errors"
	"fmt"
	"log"
	"testing"

	usearch "github.com/unum-cloud/usearch/golang"
)

// region: Examples

// TestQuickstart runs the Quickstart of golang/README.md line by line, failing where its main
// function exits, and skips with the library's note when the build leaves its quantization out.
func TestQuickstart(t *testing.T) {
	options := usearch.DefaultDenseOptions()
	options.Dimensions = 4
	options.Metric = usearch.DenseMetricAngular
	options.Quantization = usearch.ScalarI8
	index, err := usearch.DenseInitRam(options, nil)
	var refusal *usearch.Error
	if errors.As(err, &refusal) && refusal.Status == usearch.StatusUnsupported {
		t.Skip(refusal.Message)
	}
	if err != nil {
		t.Fatal(err)
	}
	defer index.Close()
	if err := index.Reserve(1_000); err != nil { // optional capacity hint; inserts grow on demand
		t.Fatal(err)
	}

	keys := []usearch.Key{usearch.KeyFromUint64(42), usearch.KeyFromUint64(43)}
	slab := []float32{0.2, 0.1, 0.2, 0.1, 0.1, 0.2, 0.1, 0.2}
	if err := index.Insert(keys, usearch.RowsOf(slab, 4), nil); err != nil {
		t.Fatal(err)
	}

	executor, err := usearch.ExecutorForRam(nil, usearch.CPUClassUnknown, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer executor.Close()
	arena, err := usearch.NewArena(executor, usearch.ResidencyRam)
	if err != nil {
		t.Fatal(err)
	}
	defer arena.Close()
	query := []float32{0.2, 0.1, 0.2, 0.1}
	matches, err := index.On(executor).Search(usearch.RowsOf(query, 4), 10, arena, nil) // on an executor, into its arena
	if err != nil {
		t.Fatal(err)
	}
	localArena, err := usearch.NewArena(nil, usearch.ResidencyRam)
	if err != nil {
		t.Fatal(err)
	}
	defer localArena.Close()
	local, err := index.Search(usearch.RowsOf(query, 4), 10, localArena, nil) // the calling goroutine, into host pages
	if err != nil {
		t.Fatal(err)
	}

	found, _, err := matches.Query(0)
	if err != nil {
		t.Fatal(err)
	}
	foundLocally, _, err := local.Query(0)
	if err != nil {
		t.Fatal(err)
	}
	const expected = "00000000-0000-0000-0000-00000000002a 00000000-0000-0000-0000-00000000002a\n"
	if printed := fmt.Sprintln(found[0], foundLocally[0]); printed != expected {
		t.Fatalf("the Quickstart printed %q", printed)
	}
}

func ExampleKey_String() {
	fmt.Println(usearch.KeyFromUint64(42))
	// Output: 00000000-0000-0000-0000-00000000002a
}

func ExampleParseKey() {
	key, err := usearch.ParseKey("00112233-4455-6677-8899-aabbccddeeff")
	if err != nil {
		log.Fatal(err)
	}
	integer, integral := key.Uint64()
	fmt.Println(key, integer, integral)
	// Output: 00112233-4455-6677-8899-aabbccddeeff 0 false
}

func ExampleDenseIndex() {
	options := usearch.DefaultDenseOptions()
	options.Dimensions = 3
	options.Metric = usearch.DenseMetricEuclidean

	index, err := usearch.DenseInitRam(options, nil)
	if err != nil {
		log.Fatal(err)
	}
	defer index.Close()

	if err := index.Reserve(3); err != nil {
		log.Fatal(err)
	}
	rows := []float32{1, 0, 0, 0, 1, 0, 0, 0, 1}
	keys := []usearch.Key{usearch.KeyFromUint64(1), usearch.KeyFromUint64(2), usearch.KeyFromUint64(3)}
	if err := index.Insert(keys, usearch.RowsOf(rows, 3), nil); err != nil {
		log.Fatal(err)
	}

	arena, err := usearch.NewArena(nil, usearch.ResidencyRam)
	if err != nil {
		log.Fatal(err)
	}
	defer arena.Close()
	matches, err := index.Search(usearch.RowsOf([]float32{0, 1, 0}, 3), 2, arena, nil)
	if err != nil {
		log.Fatal(err)
	}
	found, _, err := matches.Query(0) // valid until the next call given arena
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(found[0])
	// Output: 00000000-0000-0000-0000-000000000002
}

func ExampleDenseIndexOn_Deferred() {
	options := usearch.DefaultDenseOptions()
	options.Dimensions = 3
	options.Metric = usearch.DenseMetricEuclidean

	index, err := usearch.DenseInitRam(options, nil)
	if err != nil {
		log.Fatal(err)
	}
	defer index.Close()
	executor, err := usearch.ExecutorForRam(nil, usearch.CPUClassUnknown, 0, 0)
	if err != nil {
		log.Fatal(err)
	}
	defer executor.Close()

	if err := index.Reserve(3); err != nil {
		log.Fatal(err)
	}
	rows := []float32{1, 0, 0, 0, 1, 0, 0, 0, 1}
	keys := []usearch.Key{usearch.KeyFromUint64(1), usearch.KeyFromUint64(2), usearch.KeyFromUint64(3)}
	if err := index.On(executor).Insert(keys, usearch.RowsOf(rows, 3), nil); err != nil {
		log.Fatal(err)
	}

	arena, err := usearch.NewArena(executor, usearch.ResidencyRam)
	if err != nil {
		log.Fatal(err)
	}
	defer arena.Close()
	call, err := index.Deferred(executor).Search(usearch.RowsOf([]float32{0, 0, 1}, 3), 1, arena, nil)
	if err != nil {
		log.Fatal(err)
	}
	matches, err := call.Wait() // a view into arena, as a blocking call's is
	if err != nil {
		log.Fatal(err)
	}
	found, _, err := matches.Query(0)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(found[0])
	// Output: 00000000-0000-0000-0000-000000000003
}

// TestSequenceSnippet runs the Sequence Indexes snippet of golang/README.md, adding the arena it
// views and the checks it skips, and skips with the library's note when the build omits the metric.
func TestSequenceSnippet(t *testing.T) {
	index, err := usearch.SequenceInitRam(usearch.SequenceOptions{Metric: usearch.SequenceMetricUTF8Containment}, nil)
	var refusal *usearch.Error
	if errors.As(err, &refusal) && refusal.Status == usearch.StatusUnsupported {
		t.Skip(refusal.Message)
	}
	if err != nil {
		t.Fatal(err)
	}
	defer index.Close()

	words := usearch.SequencesOf([]byte("The quick brown fox"), []byte("A lazy dog"), []byte("Pack my box"))
	keys := []usearch.Key{usearch.KeyFromUint64(1), usearch.KeyFromUint64(2), usearch.KeyFromUint64(3)}
	if err := index.Insert(keys, words, nil); err != nil {
		t.Fatal(err)
	}

	arena, err := usearch.NewArena(nil, usearch.ResidencyRam)
	if err != nil {
		t.Fatal(err)
	}
	defer arena.Close()
	matches, err := index.Search(usearch.SequencesOf([]byte("BROWN FOX")), 1, arena, nil)
	if err != nil {
		t.Fatal(err)
	}
	found, distances, err := matches.Query(0)
	if err != nil {
		t.Fatal(err)
	}
	// Below 2^-15 holds every query window; the rest counts what the stored text adds.
	if len(found) != 1 || len(distances) != 1 || found[0] != keys[0] || !(distances[0] < 1.0/32768) {
		t.Fatalf("found %v at %v, want %v below 2^-15", found, distances, keys[0])
	}
}

// TestShapesSnippet runs the Shape Indexes snippet of golang/README.md, adding the arena it views
// and the checks it skips, and skips with the library's note when the build leaves the metric out.
func TestShapesSnippet(t *testing.T) {
	index, err := usearch.ShapesInitRam(usearch.DefaultShapesOptions(), nil)
	var refusal *usearch.Error
	if errors.As(err, &refusal) && refusal.Status == usearch.StatusUnsupported {
		t.Skip(refusal.Message)
	}
	if err != nil {
		t.Fatal(err)
	}
	defer index.Close()

	// A 2-atom and a 3-atom molecule, x, y and z interleaved.
	molecules := usearch.ShapesOf([]float32{0, 0, 0, 1.1, 0, 0}, []float32{0, 0, 0, 1.5, 0, 0, 0, 1.5, 0})
	keys := []usearch.Key{usearch.KeyFromUint64(1), usearch.KeyFromUint64(2)}
	if err := index.Insert(keys, molecules, nil); err != nil {
		t.Fatal(err)
	}

	arena, err := usearch.NewArena(nil, usearch.ResidencyRam)
	if err != nil {
		t.Fatal(err)
	}
	defer arena.Close()
	matches, err := index.Search(usearch.ShapesOf([]float32{0, 0, 0, 1.0, 0, 0}), 1, arena, nil)
	if err != nil {
		t.Fatal(err)
	}
	found, _, err := matches.Query(0)
	if err != nil {
		t.Fatal(err)
	}
	if len(found) != 1 || found[0] != keys[0] {
		t.Fatalf("found %v, want the 2-atom molecule %v", found, keys[0])
	}
}

// TestGeospatialSnippet runs the Geospatial Indexes snippet of golang/README.md, adding the arena
// it views and the checks it skips, and skips with the library's note when the build leaves it out.
func TestGeospatialSnippet(t *testing.T) {
	index, err := usearch.GeospatialInitRam(usearch.GeospatialOptions{}, nil)
	var refusal *usearch.Error
	if errors.As(err, &refusal) && refusal.Status == usearch.StatusUnsupported {
		t.Skip(refusal.Message)
	}
	if err != nil {
		t.Fatal(err)
	}
	defer index.Close()

	stops := []usearch.GeospatialObservation{
		usearch.GeospatialAt(51.5308, -0.1238), // every other field unrecorded, NaN
		usearch.GeospatialAt(51.5320, -0.1233),
		usearch.GeospatialAt(51.5033, -0.1196),
	}
	keys := []usearch.Key{usearch.KeyFromUint64(1), usearch.KeyFromUint64(2), usearch.KeyFromUint64(3)}
	if err := index.Insert(keys, stops, nil); err != nil {
		t.Fatal(err)
	}

	arena, err := usearch.NewArena(nil, usearch.ResidencyRam)
	if err != nil {
		t.Fatal(err)
	}
	defer arena.Close()
	nearby, err := index.Within(stops[:1], usearch.GeospatialRelationNear, 500, arena, nil)
	if errors.As(err, &refusal) && refusal.Status == usearch.StatusUnsupported {
		t.Skip(refusal.Message)
	}
	if err != nil {
		t.Fatal(err)
	}
	found, _, err := nearby.Query(0) // every entry within 500 metres, with its chord metres
	if err != nil {
		t.Fatal(err)
	}
	// The first two stops lie 140 metres apart, and the third 3 kilometres south.
	if len(found) != 2 {
		t.Fatalf("found %d stops within 500 metres, want 2", len(found))
	}
}

// endregion: Examples
