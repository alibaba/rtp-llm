"""Pinned sources for the ViT proxy's private, statically linked gRPC runtime."""

# gRPC v1.73.1 and the six gitlinks it uses for the CMake build.
_SOURCES = [
    ("grpc", "grpc/grpc", "6eae42baf0dc7950a8c25d227575a0d24c9aa286", "27bce69ffcd86c36846c3343f5df2778cc07da711fd3963d67e77dd5d951a460"),
    ("abseil", "abseil/abseil-cpp", "d9e4955c65cd4367dd6bf46f4ccb8cd3d100540b", "c397cd9cca3f71724a8ddf183e7fa71c19196eaafd1dc2a3c86d3a572613a807"),
    ("boringssl", "google/boringssl", "c63fadbde60a2224c22189d14c4001bbd2a3a629", "b717df72df0023933a729bac00fa422a222949cfa84eb8500f3a9af34441fb6e"),
    ("cares", "c-ares/c-ares", "6360e96b5cf8e5980c887ce58ef727e53d77243a", "bf26e5b25e259911914a85ae847b6d723488adb5af4f8bdeb9d0871a318476e3"),
    ("protobuf", "protocolbuffers/protobuf", "3d4adad5c4c4e6a6f9f038769b8c90716065b0e4", "2f92f74bf80f7d4a48d09056fb27dd237f82c57d2d505ec401f9c330729e3022"),
    ("re2", "google/re2", "0c5616df9c0aaa44c9440d87422012423d91c7d1", "05a1960729d1053f170ba1ac52bd442cd47cdfbb95348f935fa1921439a9b80c"),
    ("zlib", "madler/zlib", "f1f503da85d52e56aae11557b4d79a42bcaa2b86", "da8937719bb6e9600a671f320934c0db3b8020c9c30fecda60b5a5ebdc9a1ea0"),
]

def _vit_proxy_sources_impl(ctx):
    archives = []
    for name, repo, revision, sha256 in _SOURCES:
        archive = name + ".tar.gz"
        ctx.download(
            url = "https://codeload.github.com/{}/tar.gz/{}".format(repo, revision),
            output = archive,
            sha256 = sha256,
        )
        archives.append(archive)
    ctx.file(
        "BUILD.bazel",
        'filegroup(name = "archives", srcs = {}, visibility = ["//visibility:public"])\n'.format(repr(archives)),
    )

vit_proxy_sources = repository_rule(implementation = _vit_proxy_sources_impl)
