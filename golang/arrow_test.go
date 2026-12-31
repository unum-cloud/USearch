// Arrow columns exported from an arena and viewed back as inputs.
//
// File: golang/arrow_test.go
// Author: Ash Vardanian
// Date: November 18, 2026

package usearch_test

import (
	"errors"
	"runtime"
	"slices"
	"testing"
	"time"

	usearch "github.com/unum-cloud/usearch/golang"
)

func TestArrowColumnsRoundTrip(t *testing.T) {
	options := usearch.DefaultDenseOptions()
	options.Dimensions = 4
	index, err := usearch.DenseInitRAM(options, nil)
	if err != nil {
		t.Fatalf("the index must initialize: %v", err)
	}
	defer index.Close()
	keys := []usearch.Key{usearch.KeyFromUint64(1), usearch.KeyFromUint64(2)}
	if err := index.Insert(keys, usearch.RowsOf([]float32{1, 0, 0, 0, 0, 1, 0, 0}, 4), nil); err != nil {
		t.Fatalf("the batch must insert: %v", err)
	}
	arena, err := usearch.NewArena(nil, usearch.ResidencyRAM)
	if err != nil {
		t.Fatalf("the arena must be made: %v", err)
	}
	defer arena.Close()
	vectors, err := index.Get(keys[1], usearch.DTypeF32, arena)
	if err != nil {
		t.Fatalf("the key must read: %v", err)
	}
	var schema usearch.ArrowSchema
	var array usearch.ArrowDeviceArray
	if err := usearch.RowsViewToArrow(vectors, &schema, &array); err != nil {
		t.Fatalf("the rows must export: %v", err)
	}
	defer schema.Release()
	defer array.Release()
	rows, err := usearch.RowsViewFromArrow(&schema, array.Array())
	if err != nil || rows.Rows() != 1 || rows.Dimensions() != 4 || rows.DType() != usearch.DTypeF32 {
		t.Fatalf("viewed %d rows of %d %v, %v", rows.Rows(), rows.Dimensions(), rows.DType(), err)
	}
	// The rows live in arena, which the search would rewind under them, so it writes into another.
	searched, err := usearch.NewArena(nil, usearch.ResidencyRAM)
	if err != nil {
		t.Fatalf("the arena must be made: %v", err)
	}
	defer searched.Close()
	matches, err := index.Search(rows, 1, searched, nil)
	if err != nil {
		t.Fatalf("the exported row must search: %v", err)
	}
	if found, _, _ := matches.Query(0); !slices.Equal(found, keys[1:]) {
		t.Fatalf("the exported row found %v", found)
	}
	var keysSchema usearch.ArrowSchema
	var keysArray usearch.ArrowDeviceArray
	if err := usearch.KeysViewToArrow(matches.KeysView(), &keysSchema, &keysArray); err != nil {
		t.Fatalf("the keys must export: %v", err)
	}
	defer keysSchema.Release()
	defer keysArray.Release()
	if exported, err := usearch.KeysViewFromArrow(&keysSchema, keysArray.Array()); err != nil || !slices.Equal(exported, keys[1:]) {
		t.Fatalf("the exported keys read %v, %v", exported, err)
	}
}

func TestAnExportKeepsItsArenaOpen(t *testing.T) {
	options := usearch.DefaultDenseOptions()
	options.Dimensions = 4
	index, err := usearch.DenseInitRAM(options, nil)
	if err != nil {
		t.Fatalf("the index must initialize: %v", err)
	}
	defer index.Close()
	key, row := usearch.KeyFromUint64(1), []float32{1, 0, 0, 0}
	if err := index.Insert([]usearch.Key{key}, usearch.RowsOf(row, 4), nil); err != nil {
		t.Fatalf("the row must insert: %v", err)
	}
	arena, err := usearch.NewArena(nil, usearch.ResidencyRAM)
	if err != nil {
		t.Fatalf("the arena must be made: %v", err)
	}
	vectors, err := index.Get(key, usearch.DTypeF32, arena)
	if err != nil {
		t.Fatalf("the key must read: %v", err)
	}
	var schema usearch.ArrowSchema
	var array usearch.ArrowDeviceArray
	if err := usearch.RowsViewToArrow(vectors, &schema, &array); err != nil {
		t.Fatalf("the row must export: %v", err)
	}
	if err := arena.Close(); !errors.Is(err, usearch.StatusContended) {
		t.Errorf("an arena closed under its export with %v", err)
	}
	if values, err := usearch.DenseValues[float32](vectors); err != nil || !slices.Equal(values, row) {
		t.Errorf("a refused close ended the views: %v, %v", values, err)
	}
	array.Release()
	schema.Release()
	if _, err := index.Get(key, usearch.DTypeF32, arena); err != nil {
		t.Errorf("a refused close left the arena unusable: %v", err)
	}
	if err := arena.Close(); err != nil {
		t.Errorf("the arena must close once its export is released: %v", err)
	}
}

func TestAnExportOutlivesItsArena(t *testing.T) {
	options := usearch.DefaultDenseOptions()
	options.Dimensions = 4
	index, err := usearch.DenseInitRAM(options, nil)
	if err != nil {
		t.Fatalf("the index must initialize: %v", err)
	}
	defer index.Close()
	key, row := usearch.KeyFromUint64(1), []float32{1, 0, 0, 0}
	if err := index.Insert([]usearch.Key{key}, usearch.RowsOf(row, 4), nil); err != nil {
		t.Fatalf("the row must insert: %v", err)
	}
	var schema usearch.ArrowSchema
	var array usearch.ArrowDeviceArray
	func() {
		arena, err := usearch.NewArena(nil, usearch.ResidencyRAM)
		if err != nil {
			t.Fatalf("the arena must be made: %v", err)
		}
		vectors, err := index.Get(key, usearch.DTypeF32, arena)
		if err != nil {
			t.Fatalf("the key must read: %v", err)
		}
		if err := usearch.RowsViewToArrow(vectors, &schema, &array); err != nil {
			t.Fatalf("the row must export: %v", err)
		}
	}()
	for range 10 {
		runtime.GC()
		time.Sleep(time.Millisecond)
	}
	rows, err := usearch.RowsViewFromArrow(&schema, array.Array())
	if err != nil {
		t.Fatalf("the exported row must read: %v", err)
	}
	searched, err := usearch.NewArena(nil, usearch.ResidencyRAM)
	if err != nil {
		t.Fatalf("the arena must be made: %v", err)
	}
	defer searched.Close()
	matches, err := index.Search(rows, 1, searched, nil)
	if err != nil {
		t.Fatalf("the exported row must search: %v", err)
	}
	if found, distances, err := matches.Query(0); err != nil || !slices.Equal(found, []usearch.Key{key}) || distances[0] > 1e-3 {
		t.Fatalf("the exported row found %v at %v, %v", found, distances, err)
	}
	array.Release()
	schema.Release()
}
