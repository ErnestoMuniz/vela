#!/usr/bin/env python3
"""Generate a C++ header embedding compiled SPIR-V shaders into libvela.a."""
import struct
import sys
from pathlib import Path


def main() -> None:
    out_path = Path(sys.argv[1])
    spv_files = [Path(p) for p in sys.argv[2:]]

    lines = [
        "#pragma once",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <string_view>",
        "",
        "namespace vela {",
        "struct EmbeddedSpv {",
        "    const char* name;",
        "    const uint32_t* words;",
        "    size_t byte_size;",
        "};",
        "",
    ]

    entries = []
    for spv in spv_files:
        raw = spv.read_bytes()
        assert len(raw) % 4 == 0, f"Invalid SPIR-V size for {spv}"
        words = struct.unpack(f"<{len(raw) // 4}I", raw)
        sym = "kSpv_" + spv.stem.replace("-", "_").replace(".", "_")
        lines.append(f"static constexpr uint32_t {sym}[] = {{")
        for i in range(0, len(words), 8):
            chunk = ", ".join(f"0x{w:08x}u" for w in words[i : i + 8])
            lines.append(f"    {chunk},")
        lines.append("};")
        entries.append((spv.name, sym, len(raw)))

    lines.append("")
    lines.append("inline const EmbeddedSpv* find_embedded_spv(std::string_view name) {")
    lines.append("    static constexpr EmbeddedSpv kTable[] = {")
    for fname, sym, sz in entries:
        lines.append(f'        {{"{fname}", {sym}, {sz}u}},')
    lines.append("    };")
    lines.append("    for (const auto& e : kTable) {")
    lines.append("        if (name == e.name) return &e;")
    lines.append("    }")
    lines.append("    return nullptr;")
    lines.append("}")
    lines.append("} // namespace vela")
    lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
