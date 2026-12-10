package hip

import core "github.com/dappcore/go"

func ExampleDiscoverModels() {
	models, err := DiscoverModels(core.TempDir())
	core.Println(err == nil, len(models) >= 0)
	// Output: true true
}
