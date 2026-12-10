// SPDX-Licence-Identifier: EUPL-1.2

package serve

import (
	core "github.com/dappcore/go"
	execabs "golang.org/x/sys/execabs"
)

// ResolveBinary picks the lem the app spawns: the configured path when given
// (LEM_BINARY), else a lem shipped beside the app's own executable, else "lem"
// on PATH.
//
//	m := serve.NewManager(serve.ResolveBinary(core.Getenv("LEM_BINARY")), ":36911")
func ResolveBinary(configured string) string {
	if configured != "" {
		return configured
	}
	if r := core.Executable(); r.OK {
		if beside := core.PathJoin(core.PathDir(r.Value.(string)), lemName()); isFile(beside) {
			return beside
		}
	}
	return "lem"
}

// metallibFor finds the GPU kernels a plain (non-embed) lem build needs, when
// MLX_METALLIB_PATH isn't already set: beside the binary, in a bundle's lib/,
// or in the repo's build/dist/lib for a dev-tree bin/lem. "" when there are
// none (an embed build carries its own and needs nothing).
//
//	metallibFor("/repo/bin/lem") // "/repo/build/dist/lib/mlx.metallib"
func metallibFor(binary string) string {
	if core.Getenv("MLX_METALLIB_PATH") != "" {
		return ""
	}
	path := binary
	if !core.PathIsAbs(path) {
		found, err := execabs.LookPath(path)
		if err != nil {
			return ""
		}
		path = found
	}
	dir := core.PathDir(path)
	for _, candidate := range []string{
		core.PathJoin(dir, "mlx.metallib"),
		core.PathJoin(dir, "..", "lib", "mlx.metallib"),
		core.PathJoin(dir, "..", "build", "dist", "lib", "mlx.metallib"),
	} {
		if isFile(candidate) {
			return candidate
		}
	}
	return ""
}

func lemName() string {
	if core.OS() == "windows" {
		return "lem.exe"
	}
	return "lem"
}

func isFile(path string) bool {
	r := core.Stat(path)
	if !r.OK {
		return false
	}
	info, ok := r.Value.(interface{ IsDir() bool })
	return ok && !info.IsDir()
}
