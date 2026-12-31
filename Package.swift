// swift-tools-version:6.4

import PackageDescription

// The C surface is consumed as a library, not as sources: `src/dense_index.cpp` pulls the whole
// NumKong, ForkUnion, and StringZilla stack, has a CUDA sibling SwiftPM cannot drive, and is
// built by CMake into `libusearch_static` for every other binding already. SwiftPM links the
// artifact bundle CMake produced. A checkout points `USEARCH_SWIFT_ARTIFACT` at the one
// `cmake --build --preset swift` wrote, relative to this directory; everyone else downloads the
// release's, whose checksum the release workflow writes.
//
// NumKong is a source dependency rather than a header one: its matrix views are the batch
// currency of every verb here, and its low-precision types are how a caller builds an `E4M3` row
// in the first place. Its revision is the commit `cmake/usearch_siblings.cmake` pins.
let release = "https://github.com/unum-cloud/USearch/releases/download/v3.0.0-rc.1"
let checksum = "0000000000000000000000000000000000000000000000000000000000000000"

let library: [Target]
if let artifact = Context.environment["USEARCH_SWIFT_ARTIFACT"] {
    library = [.binaryTarget(name: "USearchC", path: artifact)]
}
else {
    library = [.binaryTarget(name: "USearchC", url: "\(release)/USearchC.artifactbundle.zip", checksum: checksum)]
}

let package = Package(
    name: "USearch",
    platforms: [
        .macOS(.v26),
        .iOS(.v26),
        .tvOS(.v26),
        .watchOS(.v26),
        .visionOS(.v26),
    ],
    products: [
        .library(
            name: "USearch",
            targets: ["USearch"]
        )
    ],
    dependencies: [
        .package(url: "https://github.com/ashvardanian/NumKong", revision: "30418355ba791ad9e6fcedf1544267f52dcd268a")
    ],
    targets: library + [
        .target(
            name: "USearch",
            dependencies: ["USearchC", .product(name: "NumKong", package: "NumKong")],
            path: "swift",
            exclude: ["README.md", "Test.swift", "ModalitiesTest.swift"],
            sources: [
                "Types.swift", "DenseIndex.swift", "BasicIndexes.swift", "SequenceIndex.swift", "ShapesIndex.swift",
                "GeospatialIndex.swift",
            ],
            linkerSettings: [
                // The engine is C++, whose runtime is libc++ on Apple platforms and Android.
                .linkedLibrary(
                    "c++",
                    .when(platforms: [.macOS, .macCatalyst, .iOS, .tvOS, .watchOS, .visionOS, .android])
                ),
                .linkedLibrary("stdc++", .when(platforms: [.linux])),
            ]
        ),
        .testTarget(
            name: "USearchTestsSwift",
            dependencies: ["USearch", .product(name: "NumKong", package: "NumKong")],
            path: "swift",
            exclude: [
                "README.md", "Types.swift", "DenseIndex.swift", "BasicIndexes.swift", "SequenceIndex.swift",
                "ShapesIndex.swift", "GeospatialIndex.swift",
            ],
            sources: ["Test.swift", "ModalitiesTest.swift"]
        ),
    ]
)
