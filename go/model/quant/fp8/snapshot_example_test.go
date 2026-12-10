// SPDX-Licence-Identifier: EUPL-1.2
package fp8_test

import (
	"context"
	core "github.com/dappcore/go"
	"github.com/dappcore/go-inference/go/model/quant/fp8"
)

func ExampleConvertSnapshot() {
	_, err := fp8.ConvertSnapshot(context.Background(), "", "/tmp/out", nil)
	core.Println(err != nil)
	// Output:
	// true
}
