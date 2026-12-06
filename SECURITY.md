# Security policy

## Supported versions

Security fixes go into the latest release of `msfiddle` on PyPI. Older versions are not patched.

## Reporting a vulnerability

Please do not open a public issue. Email josieexception@outlook.com with a description, the affected version and, if you can, steps to reproduce. You will get a reply within a week.

## Model and data files

msfiddle loads model checkpoints with `torch.load(weights_only=True)`, which reads only tensors and plain values and refuses other objects. Training data for the experiment scripts is read with `pickle`, which can run code from the file it reads, so load only data files from a source you trust.
