#!/bin/sh
# Install the Mac pre-push gate in this checkout.
cd "$(git rev-parse --show-toplevel)" && cp tools/hooks/pre-push .git/hooks/pre-push && chmod +x .git/hooks/pre-push && echo "pre-push gate installed"
