// SPDX-Licence-Identifier: EUPL-1.2
package nf4_test

import (
	"context"
	core "github.com/dappcore/go"
	"github.com/dappcore/go-inference/go/model/quant/nf4"
)

func ExampleConvertSnapshot() {
	_, err := nf4.ConvertSnapshot(context.Background(), "", "/tmp/out", nil)
	core.Println(err != nil)
	// Output:
	// true
}
