.PHONY: build update

build:  ## build dist/Hair.app
	packaging/build.sh

update:  ## build, quit the running app, install to ~/Applications (APPS=... to change), restart if it was running
	packaging/update.sh
