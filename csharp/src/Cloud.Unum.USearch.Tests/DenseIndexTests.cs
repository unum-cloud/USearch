using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Cloud.Unum.USearch.Tests;

/// <summary>
/// The boundary of the binding: marshalling of the argument structs, key byte order, stride
/// arithmetic, handle ownership, arena lifetimes, and deferred calls. That vector search works is
/// the C library's job, and is not re-tested here.
/// </summary>
public sealed class DenseIndexTests : IDisposable
{
    private const int Dimensions = 4;

    /// <summary>Bounds every wait in these tests; a passing case never reaches it.</summary>
    private const int WaitLimitSeconds = 120;

    private readonly Executor _pool = Executor.ForRAM(threads: 1);
    private readonly Arena _arena = new();

    /// <summary>Releases the executor every test in this class fans out over, and the arena its
    /// blocking calls land in.</summary>
    public void Dispose()
    {
        this._arena.Dispose();
        this._pool.Dispose();
    }

    private static DenseOptions SmallOptions() => DenseOptions.Default with
    {
        Dimensions = Dimensions,
        Metric = DenseMetric.Euclidean,
        Quantization = DType.BF16,
        Connectivity = 16,
    };

    private static DenseIndex SmallIndex()
    {
        DenseIndex index = DenseIndex.InitRAM(SmallOptions());
        index.Reserve(64);
        return index;
    }

    private static float[] RowOf(float first) => [first, first + 1f, first + 2f, first + 3f];

    private static RowsView Rows(float[] values) => RowsView.RowsOf<float>(values, Dimensions);

    private static Key[] KeysOf(params ulong[] identities) => [.. identities.Select(identity => (Key)identity)];

    #region Names

    [Fact]
    public void ClosedSetsAreSpelledByTheLibraryTables()
    {
        Assert.Equal("shape-mismatch", Status.ShapeMismatch.Name());
        Assert.Equal("deferred", Status.Deferred.Name());
        Assert.Equal("unrecognized", ((Status)99).Name());
        Assert.Equal("f32", DType.F32.Name());
        Assert.Equal("i32", DType.I32.Name());
        Assert.Equal("spinning", Mood.Spinning.Name());
        Assert.Equal("inner", DenseMetric.Inner.Name());
        Assert.Equal("vram", Residency.VRAM.Name());
        Assert.Equal("scan", Traversal.Scan.Name());

        Assert.True(Names.TryParse("invalid-argument", out Status status));
        Assert.Equal(Status.InvalidArgument, status);
        Assert.True(Names.TryParse("parked", out Mood mood));
        Assert.Equal(Mood.Parked, mood);
        Assert.True(Names.TryParse("u1x8", out DType dtype));
        Assert.Equal(DType.U1x8, dtype);
        Assert.False(Names.TryParse("lukewarm", out Mood _));
        Assert.False(Names.TryParse("cosine", out DenseMetric _));
        Assert.Equal("nvme", Residency.NVME.Name());
        Assert.True(Names.TryParse("walk", out Traversal traversal));
        Assert.Equal(Traversal.Walk, traversal);
        Assert.False(Names.TryParse("exact", out Traversal _));
        Assert.Equal("restitch", Phase.Restitch.Name());
        Assert.True(Names.TryParse("scatter", out Phase phase));
        Assert.Equal(Phase.Scatter, phase);
        Assert.False(Names.TryParse("absent", out Phase _));
        Assert.Equal("stalled", RefineVerdict.Stalled.Name());
        Assert.True(Names.TryParse("converged", out RefineVerdict verdict));
        Assert.Equal(RefineVerdict.Converged, verdict);
        Assert.False(Names.TryParse("settled", out RefineVerdict _));
        Assert.Equal("gromov-wasserstein", ShapesMetric.GromovWasserstein.Name());
        Assert.True(Names.TryParse("wasserstein-procrustes", out ShapesMetric shapesMetric));
        Assert.Equal(ShapesMetric.WassersteinProcrustes, shapesMetric);
        Assert.True(Names.TryParse("protein-superposition", out shapesMetric));
        Assert.Equal(ShapesMetric.ProteinSuperposition, shapesMetric);
        Assert.True(Names.TryParse("rna-superposition", out shapesMetric));
        Assert.Equal(ShapesMetric.RNASuperposition, shapesMetric);
        Assert.False(Names.TryParse("gromov_wasserstein", out ShapesMetric _));

        StatusException failure = new(Status.ReadOnly, "detail");
        Assert.Equal(Status.ReadOnly, failure.Status);
    }

    #endregion Names

    #region Keys

    [Fact]
    public void KeyRendersIntegerIdentitiesInTheLowBytes()
    {
        Key key = Key.FromUInt64(42);

        Assert.Equal("00000000-0000-0000-0000-00000000002a", key.ToString());
        Assert.Equal(0x2a, key[15]);
        Assert.Equal(0, key[0]);
        Assert.True(key.TryGetUInt64(out ulong identity));
        Assert.Equal(42UL, identity);
    }

    [Fact]
    public void KeyParsesTheRenderingItPrints()
    {
        Key wide = Key.Parse("0123abcd-4567-89ef-fedc-ba9876543210");

        Assert.Equal("0123abcd-4567-89ef-fedc-ba9876543210", wide.ToString());
        Assert.Equal(0x01, wide[0]);
        Assert.Equal(0x10, wide[15]);
        Assert.False(wide.TryGetUInt64(out _));
        Assert.Equal(wide, Key.Parse("0123ABCD456789EFFEDCBA9876543210"));
        Assert.False(Key.TryParse("0123abcd", out _));
        Assert.False(Key.TryParse("0123abcd-4567-89ef-fedc-ba98765432zz", out _));
    }

    [Fact]
    public void KeyEqualityAgreesWithHashing()
    {
        Key first = 7UL;
        Key same = Key.FromUInt64(7);
        Key other = Key.Parse("0123abcd-4567-89ef-fedc-ba9876543210");

        Assert.True(first == same);
        Assert.True(first != other);
        Assert.Equal(first.GetHashCode(), same.GetHashCode());
        Assert.NotEqual(first.GetHashCode(), other.GetHashCode());
        Assert.Single(new HashSet<Key> { first, same });
    }

    [Fact]
    public void KeysCrossTheBoundaryIntact()
    {
        using DenseIndex index = SmallIndex();
        Key wide = Key.Parse("0123abcd-4567-89ef-fedc-ba9876543210");

        index.On(this._pool).Insert(new[] { wide }, Rows(RowOf(1f)));
        Assert.Equal(1UL, index.Count(wide));
        Assert.True(index.Contains(wide));
        Assert.False(index.Contains(Key.FromUInt64(1)));

        Matches found = index.On(this._pool).Search(Rows(RowOf(1f)), wanted: 1, this._arena);
        Assert.Equal(wide, found[0].Keys[0]);
    }

    #endregion Keys

    #region Constructors

    [Fact]
    public void OptionsReachTheLibraryAsTheyWereWritten()
    {
        using DenseIndex index = DenseIndex.InitRAM(SmallOptions() with { ValuesPerKey = 3 }, memoryDomains: [0]);
        DenseIndexDescription description = index.Describe();

        Assert.Equal((ulong)Dimensions, description.Metadata.Dimensions);
        Assert.Equal(16UL, description.Metadata.Connectivity);
        Assert.Equal(DenseMetric.Euclidean, description.Metadata.Metric);
        Assert.Equal(DType.BF16, description.Metadata.Quantization);
        Assert.Equal(0UL, description.Size);
        Assert.NotNull(description.CPUClass);
        Assert.Null(description.GPUClass);
        Assert.Equal("none", description.LoadPath.Name());
    }

    [Fact]
    public void ResidenciesTheBuildLacksAreRefusedByTheirOwnConstructors()
    {
        Assert.Equal(
            Status.InvalidArgument,
            Assert.Throws<StatusException>(
                () => DenseIndex.InitRAM(SmallOptions() with { Metric = (DenseMetric)9 })).Status);
        Assert.Equal(
            Status.Device,
            Assert.Throws<StatusException>(() => DenseIndex.InitVRAM(SmallOptions(), devices: [0])).Status);
        // A build without the NVMe tier refuses the view; one with it fails to open the absent checkpoint.
        Assert.Contains(
            Assert.Throws<StatusException>(
                () => DenseIndex.ViewNVME("checkpoint.safegraphs", paths: ["/mnt/nvme0"])).Status,
            new[] { Status.Unsupported, Status.IO });
    }

    #endregion Constructors

    #region DTypes & Rows

    [Fact]
    public void PackedKindsPitchByTheValuesTheyHoldRatherThanTheDimensions()
    {
        Assert.Equal(256UL, DType.F32.RowBytes(64));
        Assert.Equal(32UL, DType.U4x2.RowBytes(64));
        Assert.Equal(8UL, DType.U1x8.RowBytes(64));
        Assert.Equal(8UL, DType.U1x8.RowBytes(60));
        Assert.Equal(36UL, DType.NVFP4.RowBytes(64));

        byte[] bits = new byte[16];
        RowsView packed = RowsView.RowsOf<byte>(bits, 64, DType.U1x8);
        Assert.Equal(2, packed.Rows);
        Assert.Equal(8, packed.StrideBytes);
        Assert.Equal(64, packed.Dimensions);
        Assert.Equal(DType.U1x8, packed.DType);
        Assert.Equal(2, RowsView.RowsOf<byte>(new byte[72], 64, DType.NVFP4).Rows);
    }

    [Fact]
    public void PackedBitSetsReachTheIndexAndComeBack()
    {
        DenseOptions options = DenseOptions.Default with
        {
            Dimensions = 64,
            Metric = DenseMetric.Hamming,
            Quantization = DType.U1x8,
        };
        using DenseIndex index = DenseIndex.InitRAM(options);
        index.Reserve(4);

        byte[] stored = [0b0000_0001, 0, 0, 0, 0, 0, 0, 0b1000_0000];
        index.On(this._pool).Insert(KeysOf(1), RowsView.RowsOf<byte>(stored, 64, DType.U1x8));

        DenseVectors retrieved = index.On(this._pool).Get<U1x8>(1UL, this._arena);
        Assert.Equal(1, retrieved.Rows);
        Assert.Equal(8, retrieved.StrideBytes);
        Assert.Equal(64, retrieved.Columns);
        Assert.Equal(stored, retrieved.Row<byte>(0).ToArray());
    }

    [Fact]
    public void StridedRowsSkipThePaddingBetweenThem()
    {
        using DenseIndex index = SmallIndex();
        float[] padded = [.. RowOf(10f), 0f, 0f, .. RowOf(20f), 0f, 0f];

        RowsView rows = RowsView.StridedRowsOf<float>(
            padded, rows: 2, dimensions: Dimensions, strideBytes: 6 * sizeof(float), DType.F32);
        index.On(this._pool).Insert(KeysOf(1, 2), rows);

        Matches found = index.On(this._pool).Search(Rows(RowOf(20f)), wanted: 1, this._arena);
        Assert.Equal(Key.FromUInt64(2), found[0].Keys[0]);
    }

    [Fact]
    public void RowsViewsRefuseLayoutsNoSlabCouldHold()
    {
        float[] slab = new float[8];

        Assert.Equal(
            Status.UnsupportedLayout,
            Assert.Throws<StatusException>(
                () => RowsView.StridedRowsOf<float>(slab, 2, Dimensions, 8, DType.F32)).Status);
        Assert.Equal(
            Status.ShapeMismatch,
            Assert.Throws<StatusException>(
                () => RowsView.StridedRowsOf<float>(slab, 3, Dimensions, 16, DType.F32)).Status);
        Assert.Equal(
            Status.UnsupportedLayout,
            Assert.Throws<StatusException>(() => RowsView.RowsOf<float>(slab, Dimensions, DType.F64)).Status);
        Assert.Equal(
            Status.UnknownKind,
            Assert.Throws<StatusException>(() => RowsView.RowsOf<short>(new short[4], Dimensions)).Status);
    }

    #endregion DTypes & Rows

    #region Filtered Search

    [Fact]
    public void FilteredSearchesAdmitOnlyWhatThePredicateApproves()
    {
        using DenseIndex index = SmallIndex();
        index.On(this._pool).Insert(KeysOf(1, 2, 3, 4), Rows([.. RowOf(1f), .. RowOf(2f), .. RowOf(3f), .. RowOf(4f)]));

        Matches found = index.On(this._pool).Search(
            Rows(RowOf(1f)), wanted: 4, this._arena,
            predicate: KeyPredicate.Each(key => key.TryGetUInt64(out ulong identity) && identity % 2 == 0));

        Assert.Equal(2, found[0].Count);
        foreach (Key key in found[0].Keys)
        {
            Assert.True(key.TryGetUInt64(out ulong identity));
            Assert.Equal(0UL, identity % 2);
        }
    }

    [Theory]
    [InlineData(PredicateCost.Expensive)]
    [InlineData(PredicateCost.Cheap)]
    public void BatchPredicatesAdmitOnlyWhatTheyApprove(PredicateCost cost)
    {
        using DenseIndex index = SmallIndex();
        index.On(this._pool).Insert(KeysOf(1, 2, 3, 4), Rows([.. RowOf(1f), .. RowOf(2f), .. RowOf(3f), .. RowOf(4f)]));

        KeyPredicate even = KeyPredicate.Batch(
            (keys, admissions) =>
            {
                for (int position = 0; position != keys.Length; ++position)
                {
                    bool admitted = keys[position].TryGetUInt64(out ulong identity) && identity % 2 == 0;
                    admissions[position] = admitted ? Admission.Admit : Admission.Reject;
                }
            },
            cost);
        Matches found = index.On(this._pool).Search(Rows(RowOf(1f)), wanted: 4, this._arena, predicate: even);

        Assert.Equal(cost, even.Cost);
        Assert.True(new HashSet<Key>(KeysOf(2, 4)).SetEquals(found[0].Keys.ToArray()));
    }

    [Fact]
    public void ProductsAdmitOnlyWhatThePredicateApproves()
    {
        using DenseIndex index = DenseIndex.InitRAM(SmallOptions() with { Metric = DenseMetric.Inner });
        index.On(this._pool).Insert(KeysOf(1, 2, 3), Rows([.. RowOf(1f), .. RowOf(2f), .. RowOf(3f)]));

        bool firstRow = true;
        DenseProducts products = index.On(this._pool).Multiply(
            Rows([.. RowOf(1f), .. RowOf(2f)]), this._arena, wanted: 1,
            predicate: KeyPredicate.Each(key => firstRow ? key != Key.FromUInt64(1) : key == Key.FromUInt64(1)),
            progress: (_, _) =>
            {
                firstRow = false;
                return true;
            });
        Key first = Assert.Single(products.Keys(0).ToArray());
        Assert.Contains(first, KeysOf(2, 3));
        Assert.Equal(Key.FromUInt64(1), Assert.Single(products.Keys(1).ToArray()));
        Assert.Equal(3UL, products.Required);
        Assert.Equal(first == Key.FromUInt64(2) ? 40d : 50d, Assert.Single(products.Scores(0).ToArray()), 6);
        Assert.Equal(40d, Assert.Single(products.Scores(1).ToArray()), 6);

        DenseProducts none = index.On(this._pool).Multiply(
            Rows(RowOf(1f)), this._arena, predicate: KeyPredicate.Each(_ => false));
        Assert.Empty(none.Keys(0).ToArray());
        Assert.Equal(0UL, none.Required);
    }

    #endregion Filtered Search

    #region Progress

    [Fact]
    public void ProgressHearsTheCallAndCancelsItWhenAnsweredFalse()
    {
        using DenseIndex index = SmallIndex();
        ulong heard = 0;
        index.On(this._pool).Insert(
            KeysOf(1, 2), Rows([.. RowOf(1f), .. RowOf(2f)]), progress: (completed, total) =>
            {
                heard = total;
                return true;
            });
        Assert.Equal(2UL, heard);

        // Reports come after each slice of a batch, so a cancel stops the slices after the first.
        float[] queries = [.. Enumerable.Range(0, 20).SelectMany(query => RowOf(query))];
        Assert.Equal(
            Status.Cancelled,
            Assert.Throws<StatusException>(
                () => index.On(this._pool).Search(
                    Rows(queries), wanted: 1, this._arena, progress: (_, _) => false)).Status);

        // The report that closes a call can cancel it too, with nothing left to stop.
        Assert.Equal(
            Status.Cancelled,
            Assert.Throws<StatusException>(
                () => index.On(this._pool).Search(
                    Rows(RowOf(1f)), wanted: 1, this._arena, progress: (_, _) => false)).Status);
        using DenseIndex inner = DenseIndex.InitRAM(SmallOptions() with { Metric = DenseMetric.Inner });
        inner.On(this._pool).Insert(KeysOf(1), Rows(RowOf(1f)));
        Assert.Equal(
            Status.Cancelled,
            Assert.Throws<StatusException>(
                () => inner.On(this._pool).Multiply(Rows(RowOf(1f)), this._arena, progress: (_, _) => false)).Status);
        Assert.Equal(
            Status.Cancelled,
            Assert.Throws<StatusException>(
                () => inner.On(this._pool).Maxsim(
                    Rows(RowOf(1f)), rowsPerQuery: 1, wanted: 1, this._arena, progress: (_, _) => false)).Status);

        // A checkpoint's closing report comes before it publishes, so a stop there publishes nothing.
        Assert.Equal(
            Status.Cancelled,
            Assert.Throws<StatusException>(
                () => index.On(this._pool).SaveBuffer(this._arena, progress: (_, _) => false)).Status);
        string path = Path.Combine(Path.GetTempPath(), $"usearch-{Guid.NewGuid():N}.safegraphs");
        try
        {
            Assert.Equal(
                Status.Cancelled,
                Assert.Throws<StatusException>(
                    () => index.On(this._pool).Save(path, progress: (_, _) => false)).Status);
        }
        finally
        {
            File.Delete(path);
        }
    }

    #endregion Progress

    #region Executors

    /// <summary>Reads <paramref name="name"/> back through <paramref name="parse"/>.</summary>
    private static int ReadBack(string name, Func<NativeBytesView, int> parse)
    {
        IntPtr data = Marshal.StringToCoTaskMemUTF8(name);
        try
        {
            return parse(new NativeBytesView { Data = data, Length = (nuint)System.Text.Encoding.UTF8.GetByteCount(name) });
        }
        finally
        {
            Marshal.FreeCoTaskMem(data);
        }
    }

    [Fact]
    public void EveryClassNameReadsBackThroughTheLibrary()
    {
        (Func<NativeBytesView, int> Parse, Func<int, IntPtr> Spell)[] classes =
        [
            (view => NativeMethods.usearch_cpu_class_from_name(view, out int read) == Status.Success ? read : -1,
                NativeMethods.usearch_cpu_class_name),
            (view => NativeMethods.usearch_gpu_class_from_name(view, out int read) == Status.Success ? read : -1,
                NativeMethods.usearch_gpu_class_name),
            (view => NativeMethods.usearch_nvme_class_from_name(view, out int read) == Status.Success ? read : -1,
                NativeMethods.usearch_nvme_class_name),
        ];
        // Classes keep their registry values forever, and a class this build lacks spells "unrecognized".
        foreach ((Func<NativeBytesView, int> parse, Func<int, IntPtr> spell) in classes)
            for (int code = 1; code <= byte.MaxValue; ++code)
            {
                string spelled = Marshal.PtrToStringUTF8(spell(code)) ?? string.Empty;
                if (spelled != "unrecognized") Assert.Equal(code, ReadBack(spelled, parse));
            }
        foreach (CPUClass cpuClass in Enum.GetValues<CPUClass>())
            Assert.NotEqual("unknown", cpuClass.Name());
        foreach (GPUClass gpuClass in Enum.GetValues<GPUClass>())
            Assert.NotEqual("unknown", gpuClass.Name());
        foreach (NVMEClass nvmeClass in Enum.GetValues<NVMEClass>())
            Assert.NotEqual("unknown", Marshal.PtrToStringUTF8(NativeMethods.usearch_nvme_class_name((int)nvmeClass)));
    }

    [Fact]
    public void GPUNamesReadAsPositions()
    {
        Assert.Equal(Status.InvalidArgument,
            Assert.Throws<StatusException>(() => Names.DeviceFromName("cuda")).Status);
        Assert.Equal(Status.Device,
            Assert.Throws<StatusException>(() => Names.DeviceFromName("cuda:4096")).Status);
    }

    [Fact]
    public void NVMEExecutorsOpenTheNamedEngine()
    {
        using Executor drives = Executor.ForNVME(threads: 1, nvmeClass: NVMEClass.POSIX);
        Assert.NotNull(drives);
    }

    [Fact]
    public void ExecutorsDrainAndRefuseEveryVerbOnceDisposed()
    {
        Executor pool = Executor.ForRAM(threads: 1, memoryDomains: [0]);
        pool.Drain(Mood.Spinning);
        pool.Dispose();
        pool.Dispose();

        Assert.Equal(Status.Uninitialized, Assert.Throws<StatusException>(() => pool.Drain()).Status);

        using DenseIndex index = SmallIndex();
        Assert.Equal(
            Status.Uninitialized,
            Assert.Throws<StatusException>(() => index.On(pool).Insert(KeysOf(1), Rows(RowOf(1f)))).Status);
        Assert.Equal(
            Status.Uninitialized,
            Assert.Throws<StatusException>(() => index.Deferred(pool).Insert(KeysOf(1), Rows(RowOf(1f)))).Status);
    }

    [Fact]
    public void TheIndexItselfRunsOnTheCallersThread()
    {
        using DenseIndex index = SmallIndex();
        index.Insert(KeysOf(1, 2), Rows([.. RowOf(1f), .. RowOf(2f)]));

        Matches found = index.Search(Rows(RowOf(2f)), wanted: 1, this._arena);
        Assert.Equal(Key.FromUInt64(2), found[0].Keys[0]);
        Assert.Equal(0UL, index.Refine().Changed);
    }

    [Fact]
    public void AdoptedStreamsPairWithTheDevices()
    {
        Assert.Equal(
            Status.ShapeMismatch,
            Assert.Throws<StatusException>(() => Executor.ForVRAM(devices: [0, 1], streams: [1])).Status);
    }

    [Fact]
    public void ExecutorsAnswerWhereTheyCompute()
    {
        Assert.Equal(Residency.RAM, this._pool.Residency);
        Executor disposed = Executor.ForRAM(threads: 1);
        disposed.Dispose();
        Assert.Equal(Residency.RAM, disposed.Residency);
    }

    #endregion Executors

    #region Geometry

    [Fact]
    public void ZeroDimensionsAreRefusedAtInit()
    {
        Assert.Equal(
            Status.ConfigMismatch,
            Assert.Throws<StatusException>(() => DenseIndex.InitRAM(DenseOptions.Default)).Status);
    }

    [Fact]
    public void FreshIndexInsertsWithoutAReservation()
    {
        using DenseIndex index = DenseIndex.InitRAM(SmallOptions());

        index.On(this._pool).Insert(KeysOf(1), Rows(RowOf(1f)));
        Assert.Equal(1UL, index.Describe().Size);
        Assert.Equal(1UL, index.On(this._pool).Count(1UL));
    }

    [Fact]
    public void MismatchedRowWidthsAreRefusedByTheLibrary()
    {
        using DenseIndex index = SmallIndex();
        RowsView narrow = RowsView.RowsOf<float>(new float[] { 1f, 2f, 3f }, 3);

        Assert.Equal(
            Status.ShapeMismatch,
            Assert.Throws<StatusException>(() => index.On(this._pool).Insert(KeysOf(1), narrow)).Status);
        Assert.Equal(
            Status.ShapeMismatch,
            Assert.Throws<StatusException>(() => index.On(this._pool).Search(narrow, wanted: 1, this._arena)).Status);
    }

    [Fact]
    public void KeyRunsAreCheckedAgainstTheRowsTheyAccompany()
    {
        using DenseIndex index = SmallIndex();

        Assert.Equal(
            Status.ShapeMismatch,
            Assert.Throws<StatusException>(
                () => index.On(this._pool).Insert(KeysOf(1), Rows([.. RowOf(1f), .. RowOf(2f)]))).Status);
    }

    [Fact]
    public void NegativeBoundsAndMissingArenasAreRefused()
    {
        using DenseIndex index = SmallIndex();

        Assert.Equal(
            Status.InvalidArgument,
            Assert.Throws<StatusException>(() => index.Search(Rows(RowOf(1f)), wanted: -1, this._arena)).Status);
        Assert.Equal(
            Status.Uninitialized,
            Assert.Throws<StatusException>(() => index.Search(Rows(RowOf(1f)), wanted: 1, null!)).Status);
    }

    #endregion Geometry

    #region Batches & Outputs

    [Fact]
    public void BatchedRowsAndQueriesKeepTheirLanes()
    {
        using DenseIndex index = SmallIndex();
        index.On(this._pool).Insert(KeysOf(1, 2, 3), Rows([.. RowOf(10f), .. RowOf(20f), .. RowOf(30f)]));
        Assert.Equal(3UL, index.Describe().Size);

        Matches found = index.On(this._pool).Search(Rows([.. RowOf(30f), .. RowOf(10f)]), wanted: 2, this._arena);

        Assert.Equal(2, found.Queries);
        Assert.Equal(2, found[0].Count);
        Assert.Equal(2, found[1].Count);
        Assert.Equal(Key.FromUInt64(3), found[0].Keys[0]);
        Assert.Equal(Key.FromUInt64(1), found[1].Keys[0]);
        Assert.Equal(2, found[0].Distances.Length);
        Assert.Equal(0d, found[0].Distances[0], 6);
    }

    [Fact]
    public void SearchesReportFewerMatchesThanWantedWithoutReadingPastThem()
    {
        using DenseIndex index = SmallIndex();
        index.On(this._pool).Insert(KeysOf(1), Rows(RowOf(1f)));

        Matches found = index.On(this._pool).Search(Rows(RowOf(1f)), wanted: 8, this._arena);

        Assert.Equal(8, found.Columns);
        Assert.Equal(1, found[0].Count);
        Assert.Single(found[0].Keys.ToArray());
        Assert.Single(found[0].Distances.ToArray());

        // A zero wanted lands only zeroed counts, with no keys or distances behind them.
        Matches none = index.On(this._pool).Search(Rows(RowOf(1f)), wanted: 0, this._arena);
        Assert.Equal(0, none.Columns);
        Assert.Equal(0, none[0].Count);
        Assert.True(none[0].Keys.IsEmpty);
    }

    [Fact]
    public void ScansScoreEveryRowSoEveryQueryFindsItself()
    {
        using DenseIndex index = DenseIndex.InitRAM(DenseOptions.Default with { Dimensions = Dimensions });
        index.Reserve(4);
        float[] rows = [1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f, 0.5f, 0.5f, 0.5f, 0.5f];
        index.On(this._pool).Insert(KeysOf(1, 2, 3, 4), Rows(rows));

        Matches found = index.On(this._pool).Search(Rows(rows), wanted: 1, this._arena, traversal: Traversal.Scan);

        Assert.Equal(4, found.Queries);
        for (int query = 0; query < found.Queries; query++)
        {
            Assert.Equal(Key.FromUInt64((ulong)query + 1), found[query].Keys[0]);
        }
    }

    [Fact]
    public void TraversalStatisticsAreReportedAndAccumulate()
    {
        using DenseIndex index = SmallIndex();
        DenseTraversalStats insertion = new();
        index.On(this._pool).Insert(KeysOf(1, 2), Rows([.. RowOf(1f), .. RowOf(2f)]), stats: insertion);

        DenseTraversalStats query = new();
        index.On(this._pool).Search(Rows(RowOf(1f)), wanted: 2, this._arena, stats: query);
        Assert.True(query.ComputedDistances > 0);

        ulong before = query.ComputedDistances;
        query.Accumulate(insertion);
        Assert.Equal(before + insertion.ComputedDistances, query.ComputedDistances);
    }

    [Fact]
    public void DTypesOtherThanFloatCross()
    {
        using DenseIndex index = DenseIndex.InitRAM(SmallOptions() with { Quantization = DType.I8 });
        index.Reserve(4);

        index.On(this._pool).Insert(KeysOf(1), RowsView.RowsOf<sbyte>(new sbyte[] { 1, 2, 3, 4 }, Dimensions));
        index.On(this._pool).Insert(KeysOf(2), RowsView.RowsOf<byte>(new byte[] { 1, 2, 3, 4 }, Dimensions));

        DenseVectors retrieved = index.Get<F64>(2UL, this._arena);
        Assert.Equal(new double[] { 1, 2, 3, 4 }, retrieved.Row<double>(0).ToArray());
    }

    #endregion Batches & Outputs

    #region Refinement & Linear Algebra

    [Fact]
    public void RefinementAndAuditsLeaveTheGraphSearchable()
    {
        using DenseIndex index = SmallIndex();
        index.On(this._pool).Insert(KeysOf(1, 2, 3), Rows([.. RowOf(1f), .. RowOf(2f), .. RowOf(3f)]));

        RefineReport report = index.On(this._pool).Refine(expansionFactor: 64);
        DenseReachability reachability = index.On(this._pool).Health();

        Assert.True(report.Changed <= report.Reselected);
        Assert.Equal(3UL, report.Reachability.Audited);
        Assert.Equal(3UL, reachability.Audited);
        Assert.Equal(3UL, reachability.Reachable);
        Matches nearest = index.Search(Rows(RowOf(3f)), wanted: 1, this._arena);
        Assert.Equal(Key.FromUInt64(3), nearest[0].Keys[0]);
    }

    [Fact]
    public void ReshardCutsOneSourceIntoItsTargetsAndGathersThemBack()
    {
        using DenseIndex index = SmallIndex();
        using DenseIndex left = SmallIndex();
        using DenseIndex right = SmallIndex();
        index.On(this._pool).Insert(KeysOf(1, 2, 3), Rows([.. RowOf(1f), .. RowOf(2f), .. RowOf(3f)]));

        index.On(this._pool).Reshard([index], [left, right], seed: 7);
        Assert.Equal(3UL, left.Describe().Size + right.Describe().Size);
        Assert.Equal(0UL, index.Describe().Size);

        // Every source stays the caller's, so the emptied ones still answer.
        index.On(this._pool).Reshard([index, left, right], [index]);
        Assert.Equal(3UL, index.Describe().Size);
        Assert.Equal(0UL, left.Count(1UL) + right.Count(1UL));
    }

    [Fact]
    public void PlansKeepAStoppedRoundUntilFinished()
    {
        using DenseIndex index = SmallIndex();
        index.On(this._pool).Insert(KeysOf(1, 2, 3), Rows([.. RowOf(1f), .. RowOf(2f), .. RowOf(3f)]));
        using DenseRefinePlan plan = new();

        Assert.Equal(Phase.None, plan.Phase.Phase);
        Assert.Equal(
            Status.Cancelled,
            Assert.Throws<StatusException>(
                () => index.On(this._pool).Refine(progress: (_, _) => false, plan: plan)).Status);
        Assert.NotEqual(Phase.Done, plan.Phase.Phase);

        index.On(this._pool).Refine(plan: plan);
        Assert.Equal(Phase.Done, plan.Phase.Phase);
        Assert.Equal(RefineVerdict.Converged, index.On(this._pool).RefinePlanFinish(plan).Verdict);
        Assert.Equal(
            Status.InvalidArgument,
            Assert.Throws<StatusException>(() => index.On(this._pool).RefinePlanFinish(plan)).Status);
    }

    private void Stop(DenseIndex index, DenseRefinePlan plan)
    {
        Assert.Throws<StatusException>(
            () => index.On(this._pool).Refine(progress: (_, _) => false, plan: plan));
        Assert.Equal(
            Status.Contended,
            Assert.Throws<StatusException>(
                () => index.On(this._pool).Insert(KeysOf(6), Rows(RowOf(6f)))).Status);
    }

    /// <summary>Stops a plan nothing references once this frame returns.</summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    [SuppressMessage("Reliability", "CA2000", Justification = "The finalizer is what frees this plan.")]
    private void StopDropped(DenseIndex index) => this.Stop(index, new DenseRefinePlan());

    [Fact]
    public void RefusedDisposedAndDroppedPlansReopenTheirIndex()
    {
        using DenseIndex index = SmallIndex();
        index.On(this._pool).Reserve(8);
        index.On(this._pool).Insert(KeysOf(1, 2, 3), Rows([.. RowOf(1f), .. RowOf(2f), .. RowOf(3f)]));

        // A finish another call's executor refuses leaves the plan live for the next one
        using DenseRefinePlan plan = new();
        index.On(this._pool).Refine(plan: plan);
        using ManualResetEventSlim entered = new(), released = new();
        Thread holding = new(() => index.On(this._pool).Refine(
            progress: (_, _) =>
            {
                entered.Set();
                return released.Wait(TimeSpan.FromSeconds(10));
            },
            plan: plan));
        holding.Start();
        entered.Wait();
        Assert.Equal(
            Status.Contended,
            Assert.Throws<StatusException>(() => index.On(this._pool).RefinePlanFinish(plan)).Status);
        released.Set();
        holding.Join();
        index.On(this._pool).RefinePlanFinish(plan);
        index.On(this._pool).Insert(KeysOf(4), Rows(RowOf(4f)));

        // A plan disposed while its deferred call runs is freed once the call is final
        DenseRefinePlan disposed = new();
        using (Deferred<RefineReport> running = index.Deferred(this._pool).Refine(plan: disposed))
        {
            disposed.Dispose();
            running.Wait();
        }

        index.On(this._pool).Insert(KeysOf(5), Rows(RowOf(5f)));
        Assert.Equal(
            Status.Uninitialized,
            Assert.Throws<StatusException>(() => index.On(this._pool).Refine(plan: disposed)).Status);

        this.StopDropped(index);
        GC.Collect();
        GC.WaitForPendingFinalizers();
        index.On(this._pool).Insert(KeysOf(6), Rows(RowOf(6f)));
        Assert.Equal(6UL, index.Describe().Size);
    }

    [Fact]
    public void ReshardKeepsEveryEntryAndLoadNVMEWantsAManifest()
    {
        string path = Path.Combine(Path.GetTempPath(), $"usearch-{Guid.NewGuid():N}.safegraphs");
        try
        {
            using DenseIndex index = SmallIndex();
            index.On(this._pool).Insert(KeysOf(1, 2, 3), Rows([.. RowOf(1f), .. RowOf(2f), .. RowOf(3f)]));

            index.On(this._pool).Reshard([index], [index], memoryDomains: [], shardCapacity: 8);
            Assert.Equal(3UL, index.Describe().Size);

            index.On(this._pool).Save(path);
            using Executor drives = Executor.ForNVME(threads: 1);
            Assert.Equal(
                Status.Unsupported,
                Assert.Throws<StatusException>(() => DenseIndex.LoadNVME(path, executor: drives)).Status);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void SampleDrawsEveryEntryOfASmallIndex()
    {
        using DenseIndex index = SmallIndex();
        index.On(this._pool).Insert(KeysOf(1, 2, 3), Rows([.. RowOf(1f), .. RowOf(2f), .. RowOf(3f)]));

        Sample sample = index.On(this._pool).Sample(8, this._arena, new DenseSampleConfig { Seed = 42 });

        Assert.Equal(3, sample.Count);
        Assert.Equal(3, sample.Parents.Queries);
        Assert.Equal(9, sample.Coordinates.Length);
    }

    [Fact]
    public void LateInteractionSumsTheMaximaOfEveryQueryRow()
    {
        DenseOptions options = DenseOptions.Default with
        {
            Dimensions = Dimensions,
            Metric = DenseMetric.Inner,
            ValuesPerKey = 2,
        };
        using DenseIndex index = DenseIndex.InitRAM(options);
        index.Reserve(8);

        float[] tokens = [1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f];
        index.On(this._pool).Insert(KeysOf(1, 1, 2, 2), Rows(tokens));

        float[] query = [1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f];
        DenseProducts scored = index.On(this._pool).Maxsim(Rows(query), rowsPerQuery: 2, wanted: 2, this._arena);

        Assert.Equal([Key.FromUInt64(1), Key.FromUInt64(2)], scored.Keys(0).ToArray());
        ReadOnlySpan<double> scores = scored.Scores(0);
        Assert.Equal(2d, scores[0], 6);
        int bounded = scored.Keys(0).Length;
        Assert.True(index.Maxsim(Rows(query), rowsPerQuery: 2, wanted: 0, this._arena).Keys(0).Length >= bounded);
        Assert.Equal(
            Status.ShapeMismatch,
            Assert.Throws<StatusException>(
                () => index.Maxsim(
                    Rows([.. RowOf(1f), .. RowOf(2f), .. RowOf(3f)]), rowsPerQuery: 2, wanted: 1, this._arena)).Status);
    }

    [Fact]
    public void ProductsReportEveryPairTheWalkScored()
    {
        using DenseIndex index = DenseIndex.InitRAM(SmallOptions() with { Metric = DenseMetric.Inner });
        index.Reserve(2);
        index.On(this._pool).Insert(KeysOf(1, 2), Rows([1f, 0f, 0f, 0f, 0f, 2f, 0f, 0f]));

        DenseProducts products = index.On(this._pool).Multiply(Rows([1f, 1f, 0f, 0f, 0f, 3f, 0f, 0f]), this._arena);
        Assert.Equal(2, products.Queries);
        Assert.Equal(4UL, products.Required);

        Dictionary<Key, double> second = [];
        ReadOnlySpan<Key> keys = products.Keys(1);
        ReadOnlySpan<double> scores = products.Scores(1);
        for (int pair = 0; pair < keys.Length; pair++)
        {
            second[keys[pair]] = scores[pair];
        }

        Assert.Equal(0d, second[1UL], 6);
        Assert.Equal(6d, second[2UL], 6);

        DenseProducts capped = index.Multiply(Rows(RowOf(1f)), this._arena, wanted: 1);
        Assert.Single(capped.Keys(0).ToArray());

        using DenseIndex distances = SmallIndex();
        Assert.Equal(
            Status.ConfigMismatch,
            Assert.Throws<StatusException>(() => distances.Multiply(Rows(RowOf(1f)), this._arena)).Status);
    }

    #endregion Refinement & Linear Algebra

    #region Retrieval & Arenas

    [Fact]
    public void GetLandsEveryRowSharingTheKey()
    {
        using DenseIndex index = DenseIndex.InitRAM(SmallOptions() with { ValuesPerKey = 3 });
        index.On(this._pool).Reserve(64);

        Key shared = 5UL;
        index.On(this._pool).Insert(new[] { shared, shared, shared }, Rows([.. RowOf(1f), .. RowOf(2f), .. RowOf(3f)]));

        using Arena other = new(this._pool, Residency.RAM);
        DenseVectors first = index.On(this._pool).Get<F32>(shared, this._arena);
        DenseVectors second = index.Get<F32>(1UL, other);
        Assert.Equal(3, first.Rows);
        Assert.Equal(Dimensions, first.Columns);
        Assert.Equal(Dimensions * sizeof(float), first.StrideBytes);
        Assert.Equal(RowOf(3f), first.Row<float>(2).ToArray());
        Assert.Equal(0, second.Rows);
        Assert.Equal(Residency.RAM, other.Residency);
        Assert.Equal(3UL, index.On(this._pool).Count(shared));
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static (Arena Arena, WeakReference Executor) ArenaOfDroppedExecutor()
    {
        Executor pool = Executor.ForRAM(threads: 2, memoryDomains: [0]);
        return (new Arena(pool, Residency.RAM), new WeakReference(pool.Handle));
    }

    private static void Collect()
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
    }

    [Fact]
    public void ArenasHoldTheExecutorThatMadeThem()
    {
        (Arena arena, WeakReference executor) = ArenaOfDroppedExecutor();
        Collect();
        Assert.True(executor.IsAlive);

        using DenseIndex index = SmallIndex();
        index.Insert(KeysOf(1), Rows(RowOf(1f)));
        Assert.Equal(RowOf(1f), index.Get<F32>(1UL, arena).Row<float>(0).ToArray());
        arena.Dispose();
    }

    [Fact]
    public void ArenasAreRewoundByEveryCallThatReusesThem()
    {
        using DenseIndex index = SmallIndex();
        index.On(this._pool).Insert(KeysOf(1, 2), Rows([.. RowOf(1f), .. RowOf(2f)]));

        using Arena arena = new();
        Matches found = index.On(this._pool).Search(Rows(RowOf(1f)), wanted: 1, arena);
        QueryMatches query = found[0];
        Assert.Equal(Key.FromUInt64(1), query.Keys[0]);

        // Any verb reuses any arena.
        DenseVectors second = index.On(this._pool).Get<F32>(2UL, arena);
        Assert.Equal(RowOf(2f), second.Row<float>(0).ToArray());
        Assert.True(index.SaveBuffer(arena).Length > 0);

        arena.Dispose();
        Assert.Equal(Status.Uninitialized, Assert.Throws<StatusException>(() => index.Get<F32>(1UL, arena)).Status);
        Assert.Equal(Residency.RAM, arena.Residency);
    }

    [Fact]
    public void ADisposeRefusedUnderAReadLeavesTheArenaServing()
    {
        using DenseIndex index = SmallIndex();
        index.Insert(KeysOf(1, 2), Rows([.. RowOf(1f), .. RowOf(2f)]));
        using Arena arena = new();
        DenseVectors first = index.Get<F32>(1UL, arena);

        // One call took the new arena, which is at generation 1
        using (new Stamp(arena, 1).Hold())
        {
            Assert.Equal(Status.Contended, Assert.Throws<StatusException>(arena.Dispose).Status);
        }

        Assert.Equal(RowOf(1f), first.Row<float>(0).ToArray());
        Assert.Equal(RowOf(2f), index.Get<F32>(2UL, arena).Row<float>(0).ToArray());
    }

    [Fact]
    public void ResultsOfAReusedOrDisposedArenaAreRefused()
    {
        using DenseIndex index = SmallIndex();
        index.Insert(KeysOf(1, 2), Rows([.. RowOf(1f), .. RowOf(2f)]));
        using Arena arena = new();
        DenseVectors first = index.Get<F32>(1UL, arena);
        using Deferred<DenseVectors> later = index.Deferred(this._pool).Get<F32>(2UL, arena);
        DenseVectors second = later.Wait();

        Assert.Equal(
            Status.Contended, Assert.Throws<StatusException>(() => first.Row<float>(0).ToArray()).Status);
        Assert.Equal(RowOf(2f), second.Row<float>(0).ToArray());

        arena.Dispose();
        Assert.Equal(
            Status.Uninitialized, Assert.Throws<StatusException>(() => second.Row<float>(0).ToArray()).Status);
    }

    [Fact]
    public void DefaultResultsReadAsEmpty()
    {
        Assert.True(default(Sample).Coordinates.IsEmpty && default(Sample).Keys.IsEmpty);
        Assert.True(default(DenseBatch).Keys.IsEmpty && default(Monolith).Bytes.IsEmpty);
        Assert.True(default(GeospatialObservations).Observations.IsEmpty && default(QueryMatches).Keys.IsEmpty);
    }

    [Fact]
    public void HostReadsRefuseMemoryTheHostMayNotRead()
    {
        // Arrow numbers CUDA's memory 2 and ROCm's 10, CUDA's page-locked memory 3 and Metal's 8.
        Assert.Equal(Status.Device, Assert.Throws<StatusException>(new ArenaDevice(2).Host).Status);
        Assert.Equal(Status.Device, Assert.Throws<StatusException>(new ArenaDevice(10).Host).Status);
        new ArenaDevice(3).Host();
        new ArenaDevice(8).Host();
        this._arena.Device.Host();

        DenseIndex index;
        try
        {
            index = DenseIndex.InitVRAM(SmallOptions(), devices: [0]);
        }
        catch (StatusException)
        {
            return; // no GPU device
        }

        using (index)
        using (Executor gpu = Executor.ForVRAM(devices: [0]))
        using (Arena arena = new(gpu, Residency.VRAM))
        using (Arena pinned = new(gpu, Residency.RAM))
        {
            index.On(gpu).Insert(KeysOf(1, 2), Rows([.. RowOf(1f), .. RowOf(2f)]));
            Matches found = index.On(gpu).Search(Rows(RowOf(1f)), wanted: 1, arena);
            if (arena.Device.Type is 2 or 10)
            {
                Assert.Equal(Status.Device, Assert.Throws<StatusException>(() => found[0].Count).Status);
            }
            else
            {
                Assert.Equal(Key.FromUInt64(1), found[0].Keys[0]);
            }

            Assert.Equal(Residency.VRAM, gpu.Residency);
            Assert.Equal((Residency.VRAM, Residency.RAM), (arena.Residency, pinned.Residency));
            Matches landed = index.On(gpu).Search(Rows(RowOf(2f)), wanted: 1, pinned);
            Assert.Equal(Key.FromUInt64(2), landed[0].Keys[0]);
            using Executor stranger = Executor.ForVRAM(devices: [0]);
            Assert.Equal(
                Status.Device,
                Assert.Throws<StatusException>(
                    () => index.On(stranger).Search(Rows(RowOf(2f)), wanted: 1, pinned)).Status);
            pinned.Dispose();
            Assert.Equal(
                Status.Uninitialized,
                Assert.Throws<StatusException>(
                    () => index.On(stranger).Search(Rows(RowOf(2f)), wanted: 1, pinned)).Status);
        }
    }

    #endregion Retrieval & Arenas

    #region Deferred Calls

    [Fact]
    public void DeferredCallsOnOneThreadRunOnItsWorker()
    {
        using DenseIndex index = SmallIndex();
        DenseIndexDeferredOn deferred = index.Deferred(this._pool);

        // Even a single-thread executor hands a deferred call to its worker, which holds the executor until the call is final.
        using Deferred inserted = deferred.Insert(KeysOf(1, 2), Rows([.. RowOf(1f), .. RowOf(2f)]));
        inserted.Wait();
        Assert.Equal(Status.Success, inserted.Status);

        using Deferred<Matches> searched = deferred.Search(Rows(RowOf(2f)), wanted: 1, this._arena);
        Matches found = searched.Wait();
        Assert.Equal(Status.Success, searched.Status);
        Assert.Equal(Key.FromUInt64(2), found[0].Keys[0]);
    }

    [Fact]
    public async Task DeferredCallsAreAwaitableAsync()
    {
        using DenseIndex index = SmallIndex();
        index.Insert(KeysOf(1, 2), Rows([.. RowOf(1f), .. RowOf(2f)]));
        DenseTraversalStats stats = new();

        Deferred<Matches> searched =
            index.Deferred(this._pool).Search(Rows(RowOf(1f)), wanted: 2, this._arena, stats: stats);

        Matches found = await searched;
        // The executor serves one call at a time, so the audit starts once the search is final.
        DenseReachability reachability = await index.Deferred(this._pool).Health();
        Assert.Equal(Key.FromUInt64(1), found[0].Keys[0]);
        Matches again = await searched;
        Assert.Equal(Key.FromUInt64(1), again[0].Keys[0]);
        Assert.True(stats.ComputedDistances > 0);
        Assert.Equal(2UL, reachability.Reachable);
    }

    [Fact]
    public void DeferredFailuresArriveAtTheWait()
    {
        using DenseIndex index = SmallIndex();
        RowsView narrowRows = RowsView.RowsOf<float>(new float[3], 3);

        using Deferred<Matches> mismatched = index.Deferred(this._pool).Search(narrowRows, wanted: 1, this._arena);
        StatusException failure = Assert.Throws<StatusException>(() => mismatched.Wait());
        Assert.Equal(Status.ShapeMismatch, failure.Status);
        Assert.Equal(failure.Status, Assert.Throws<StatusException>(() => mismatched.Wait()).Status);
        Assert.Equal(Status.ShapeMismatch, mismatched.Status);
    }

    [Fact]
    public void ClosingAHandleWaitsForTheDeferredCallsNamingIt()
    {
        DenseIndex index = SmallIndex();
        index.Insert(KeysOf(1), Rows(RowOf(1f)));
        Arena arena = new();

        using Deferred<DenseVectors> got = index.Deferred(this._pool).Get<F32>(1UL, arena);
        using Executor other = Executor.ForRAM(threads: 1);
        using Deferred<DenseIndexDescription> described = index.Deferred(other).Describe();
        arena.Dispose();
        index.Dispose();

        // The status turns final just after the call lets go of its arena
        got.Dispose();
        Assert.Equal(Status.Success, got.Status);
        Assert.Equal(1UL, described.Wait().Size);
        Assert.Equal(Status.Uninitialized, Assert.Throws<StatusException>(() => index.Describe()).Status);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void SubmitAndDrop(DenseIndex index, Executor pool, Arena arena) =>
        index.Deferred(pool).Get<F32>(1UL, arena);

    [Fact]
    public async Task ABusyArenaRefusesOtherCallsUntilItsDeferredCallIsFinalAsync()
    {
        using DenseIndex index = SmallIndex();
        index.Insert(KeysOf(1), Rows(RowOf(1f)));
        using Arena arena = new();

        // Hold the call until refusals are checked; the stand-in runs it on its submitter.
        using Executor pool = Executor.ForRAM(threads: 2);
        using SemaphoreSlim entered = new(0), released = new(0);
        Task<Deferred<Matches>> submission = Task.Run(() => index.Deferred(pool).Search(
            Rows(RowOf(1f)), wanted: 1, arena, progress: (_, _) =>
            {
                entered.Release();
                released.Wait();
                return true;
            }));
        Matches found;
        try
        {
            Assert.True(
                await entered.WaitAsync(TimeSpan.FromSeconds(WaitLimitSeconds)).ConfigureAwait(true),
                "A deferred call reaches its progress handler");
            Assert.Equal(Status.Contended, Assert.Throws<StatusException>(() => index.Get<F32>(1UL, arena)).Status);
            using Deferred<DenseVectors> refused = index.Deferred(this._pool).Get<F32>(1UL, arena);
            Assert.Equal(Status.Contended, refused.Status);
        }
        finally
        {
            released.Release(int.MaxValue / 2);
            // Await the call itself, so the handler finishes before the semaphores dispose.
            using Deferred<Matches> pending = await submission.ConfigureAwait(true);
            found = await pending;
        }

        // A refused call never rewound the arena, so the busy call's matches stay readable.
        Assert.Equal(Key.FromUInt64(1), found[0].Keys[0]);
        Assert.Equal(RowOf(1f), index.Get<F32>(1UL, arena).Row<float>(0).ToArray());

        SubmitAndDrop(index, this._pool, arena);
        Collect();
        this._pool.Drain();
        Collect();
        Assert.Equal(RowOf(1f), index.Get<F32>(1UL, arena).Row<float>(0).ToArray());
    }

    #endregion Deferred Calls

    #region Handles

    [Fact]
    public void DisposedHandlesRefuseEveryVerb()
    {
        DenseIndex index = SmallIndex();
        index.Dispose();
        index.Dispose();

        Assert.Equal(Status.Uninitialized, Assert.Throws<StatusException>(() => index.Describe()).Status);
        Assert.Equal(Status.Uninitialized, Assert.Throws<StatusException>(() => index.Count(1UL)).Status);
    }

    [Fact]
    public void CursorsWalkEveryRowOnceAndCloseWithTheirIndex()
    {
        DenseIndex index = SmallIndex();
        index.On(this._pool).Insert(KeysOf(1, 2, 3), Rows([.. RowOf(1f), .. RowOf(2f), .. RowOf(3f)]));

        using DenseCursor cursor = index.Cursor();
        DenseBatch batch = cursor.On(this._pool).Next(2, this._arena); // each pull names its executor
        Assert.Equal(2, batch.Count);
        Assert.Equal(Key.FromUInt64(1), batch.Keys[0]);

        batch = cursor.Next(2, this._arena);
        Assert.Equal(1, batch.Count);
        Assert.Equal(Key.FromUInt64(3), batch.Keys[0]);
        Assert.Throws<InvalidOperationException>(() => batch.Links(0));
        Assert.Equal(0, cursor.Next(2, this._arena).Count);

        index.Dispose();
        Assert.Equal(Status.Uninitialized, Assert.Throws<StatusException>(() => cursor.Next(2, this._arena)).Status);
    }

    [Fact]
    public void SearchStreamsYieldMatchesAcrossPulls()
    {
        using DenseIndex index = SmallIndex();
        index.On(this._pool).Insert(KeysOf(1, 2, 3), Rows([.. RowOf(1f), .. RowOf(2f), .. RowOf(3f)]));

        DenseSearchStream stream;
        try
        {
            stream = index.On(this._pool).SearchStream(Rows(RowOf(1f)));
        }
        catch (StatusException refused) when (refused.Status == Status.Unsupported)
        {
            return; // A residency that streams no matches yet refuses the stream itself.
        }

        using (stream)
        {
            QueryMatches pulled = stream.Next(2, this._arena);
            Assert.Equal(2, pulled.Count);
            Assert.Equal(Key.FromUInt64(1), pulled.Keys[0]);
            Assert.Equal(Key.FromUInt64(2), pulled.Keys[1]);
            pulled = stream.Next(2, this._arena);
            Assert.Equal(1, pulled.Count);
            Assert.Equal(Key.FromUInt64(3), pulled.Keys[0]);
            Assert.Equal(0, stream.Next(2, this._arena).Count);
        }
    }

    #endregion Handles

    #region Serialization

    [Fact]
    public void CheckpointsRoundTripThroughAPath()
    {
        string path = Path.Combine(Path.GetTempPath(), $"usearch-{Guid.NewGuid():N}.safegraphs");
        try
        {
            using (DenseIndex index = SmallIndex())
            {
                index.On(this._pool).Insert(KeysOf(1, 2), Rows([.. RowOf(1f), .. RowOf(2f)]));
                using Deferred saved = index.Deferred(this._pool).Save(path);
                saved.Wait();
            }

            Assert.True(File.Exists(path));

            DenseMetadata metadata = DenseIndex.MetadataRead(path, this._pool);
            Assert.Equal((ulong)Dimensions, metadata.Dimensions);
            Assert.Equal(DenseMetric.Euclidean, metadata.Metric);

            using DenseIndex restored = DenseIndex.LoadRAM(path, executor: this._pool);
            Assert.Equal((ulong)Dimensions, restored.Describe().Metadata.Dimensions);
            Assert.Equal(2UL, restored.Describe().Size);
            Matches nearest = restored.On(this._pool).Search(Rows(RowOf(2f)), wanted: 1, this._arena);
            Assert.Equal(Key.FromUInt64(2), nearest[0].Keys[0]);

            // An NVMe view resolves keys only through the key table it was opened with.
            using (Executor drives = Executor.ForNVME(threads: 1))
            using (DenseIndex keyed = DenseIndex.ViewNVME(path, executor: drives, keyTableLimit: ulong.MaxValue))
            using (DenseIndex keyless = DenseIndex.ViewNVME(path, executor: drives))
            {
                Assert.Equal(1UL, keyed.On(drives).Count(1UL));
                Assert.Equal(
                    Status.Unsupported,
                    Assert.Throws<StatusException>(() => keyless.On(drives).Count(1UL)).Status);
            }

            DenseIndex viewed;
            try
            {
                viewed = DenseIndex.ViewRAM(path);
            }
            catch (StatusException refused) when (refused.Status == Status.Unsupported)
            {
                return; // RAM serves no mapping in place yet.
            }

            using (viewed)
            {
                Assert.True(viewed.Contains(1UL));
                Assert.Equal(
                    Status.ReadOnly,
                    Assert.Throws<StatusException>(() => viewed.Insert(KeysOf(3), Rows(RowOf(3f)))).Status);
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void CheckpointsRoundTripThroughABuffer()
    {
        using DenseIndex index = SmallIndex();
        index.On(this._pool).Insert(KeysOf(1), Rows(RowOf(1f)));

        Monolith monolith = index.On(this._pool).SaveBuffer(this._arena);
        byte[] buffer = monolith.Bytes.ToArray();
        Assert.Equal(buffer.Length, monolith.Length);
        using Deferred<Monolith> again = index.Deferred(this._pool).SaveBuffer(this._arena);
        Assert.Equal(buffer, again.Wait().Bytes.ToArray());

        DenseMetadata metadata = DenseIndex.MetadataReadBuffer(buffer);
        Assert.Equal((ulong)Dimensions, metadata.Dimensions);

        using DenseIndex restored = DenseIndex.LoadRAMBuffer(buffer, executor: this._pool);
        Assert.Equal(1UL, restored.Describe().Size);
        Assert.True(restored.Contains(1UL));

        Assert.Equal(
            Status.InvalidArgument,
            Assert.Throws<StatusException>(() => DenseIndex.LoadRAMBuffer(ReadOnlySpan<byte>.Empty)).Status);
    }

    [Fact]
    public void LibraryFailuresArriveAsStatusesRatherThanMessages()
    {
        StatusException failure = Assert.Throws<StatusException>(
            () => DenseIndex.LoadRAM(
                Path.Combine(Path.GetTempPath(), "usearch-absent-checkpoint.safegraphs"), executor: this._pool));

        Assert.Equal(Status.IO, failure.Status);
    }

    #endregion Serialization

    [Fact]
    public void LibraryProbesReportSomething()
    {
        Assert.NotEmpty(Library.CapabilitiesCompiled);
        Assert.NotEmpty(Library.CapabilitiesAvailable);
        Assert.All(Library.GPUDevices, device => Assert.True(device.MemoryBytes > 0 && device.Name.Length > 0));
    }
}
