CC ?= gcc
CFLAGS := -O3 -std=c11 -Wall -Wextra -maes -msse4.2 -pthread
LDFLAGS := -pthread

all: pprpack

pprpack: pprpack.c crypto.c crypto.h
	$(CC) $(CFLAGS) -o $@ pprpack.c crypto.c $(LDFLAGS)

ps5: pprpack.c crypto.c crypto.h
ifndef PS5_PAYLOAD_SDK
	$(error PS5_PAYLOAD_SDK is undefined)
endif
	$(PS5_PAYLOAD_SDK)/bin/prospero-clang -O3 -std=c11 -Wall -Wextra -maes -msse4.2 -pthread -o pprpack.elf pprpack.c crypto.c

clean:
	rm -f pprpack pprpack.elf
