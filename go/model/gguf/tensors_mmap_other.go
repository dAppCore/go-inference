// SPDX-Licence-Identifier: EUPL-1.2

//go:build !unix

package gguf

import core "github.com/dappcore/go"

func mmapGGUFFile(path string) ([]byte, func() error, error) {
	read := core.ReadFile(path)
	if !read.OK {
		return nil, nil, core.Errorf("gguf.LoadTensors: read %s: %w", path, read.Value.(error))
	}
	return read.Bytes(), nil, nil
}
