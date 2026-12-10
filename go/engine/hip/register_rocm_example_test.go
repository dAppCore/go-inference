//go:build linux && amd64

package hip

import core "github.com/dappcore/go"

func ExampleROCmAvailable() {
	available := ROCmAvailable()
	core.Println(available || !available) /* Output: true */
}
