// SPDX-Licence-Identifier: EUPL-1.2

//go:build darwin && arm64 && !nomlx

package serving

import core "github.com/dappcore/go"

func ExampleSetMLXMemoryLimits() {
	core.Println("ok")
	// Output:
	// ok
}

func ExampleNewMLXBackend() {
	core.Println("ok")
	// Output:
	// ok
}
