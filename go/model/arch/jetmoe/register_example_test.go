// SPDX-Licence-Identifier: EUPL-1.2

package jetmoe_test

import (
	core "github.com/dappcore/go"
	"github.com/dappcore/go-inference/go/model"
	_ "github.com/dappcore/go-inference/go/model/arch/jetmoe"
)

func Example() {
	_, ok := model.LookupArch("jetmoe")
	core.Println(ok)
	// Output: true
}
