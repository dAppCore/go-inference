//go:build !linux || !amd64

package hip

import (
	core "github.com/dappcore/go"
	"github.com/dappcore/go-inference/go"
)

func ExampleROCmAvailable() { core.Println(ROCmAvailable()) /* Output: false */ }
func ExampleGetVRAMInfo()   { _, err := GetVRAMInfo(); core.Println(err != nil) /* Output: true */ }
func ExampleROCmAvailable_backendRegistration() {
	backend, ok := inference.Get("rocm")
	core.Println(ok, backend.Available())
	// Output: true false
}
