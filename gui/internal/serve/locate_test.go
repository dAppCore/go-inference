// SPDX-Licence-Identifier: EUPL-1.2

package serve

import (
	core "github.com/dappcore/go"
)

func TestLocate_ResolveBinary_Good(t *core.T) {
	core.AssertEqual(t, "/opt/lem/bin/lem", ResolveBinary("/opt/lem/bin/lem"))
}

func TestLocate_ResolveBinary_Bad(t *core.T) {
	// Nothing configured and no lem beside the test binary: PATH's lem.
	core.AssertEqual(t, "lem", ResolveBinary(""))
}

func TestLocate_metallibFor_Good(t *core.T) {
	t.Setenv("MLX_METALLIB_PATH", "")
	repo := t.TempDir()
	lib := core.PathJoin(repo, "build", "dist", "lib", "mlx.metallib")
	core.MkdirAll(core.PathDir(lib), 0o755)
	core.WriteFile(lib, []byte("kernels"), 0o644)

	core.AssertEqual(t, lib, metallibFor(core.PathJoin(repo, "bin", "lem")))
}

func TestLocate_metallibFor_Bad(t *core.T) {
	t.Setenv("MLX_METALLIB_PATH", "")
	core.AssertEqual(t, "", metallibFor(core.PathJoin(t.TempDir(), "lem"))) // none anywhere
}

func TestLocate_metallibFor_Ugly(t *core.T) {
	// Already set: the caller's choice stands, nothing is added.
	t.Setenv("MLX_METALLIB_PATH", "/somewhere/mlx.metallib")
	core.AssertEqual(t, "", metallibFor("/repo/bin/lem"))
}
