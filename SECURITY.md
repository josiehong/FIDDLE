# Security policy

## Supported versions

Security fixes go into the latest release of `msfiddle` on PyPI. Older versions are not patched.

## Reporting a vulnerability

Please do not open a public issue. Email josieexception@outlook.com with a description, the affected version and, if you can, steps to reproduce. You will get a reply within a week.

## Model and data files

msfiddle loads model checkpoints with `torch.load` and training data with `pickle`. Both can run code from the file they read. Use only the checkpoints that `msfiddle download` installs, or files from a source you trust.
