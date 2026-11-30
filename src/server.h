#ifndef NEONCODER_SERVER_H
#define NEONCODER_SERVER_H

/* `neoncoder serve ...`: argv[0] is "serve". Returns a process exit code. */
int serve_main(int argc, char **argv);

/* Performance-core count on Apple Silicon, otherwise all online CPUs. */
int nc_default_threads(void);

#endif
