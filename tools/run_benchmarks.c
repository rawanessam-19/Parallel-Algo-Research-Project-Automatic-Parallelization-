/* run_benchmarks.c - runs every built version, collects timings, checks correctness.
 *
 * Build: cl /O2 tools\run_benchmarks.c /Fe:bin\run_benchmarks.exe /Fo:build\
 * Run  : bin\run_benchmarks.exe <data.bin> <tag> <reps> <threads> [--check] [-T n]
 * e.g.   bin\run_benchmarks.exe data\highway_x1.bin highway_x1 1 1,2,4 --check
 *        bin\run_benchmarks.exe data\highway_x1.bin highway_x1 10 1,2,4,8
 * Output: results\benchmarks\benchmarks_<tag>.csv   (raw rows printed by each program)
 *         results\summary\summary_<tag>.csv      (mean total time, speedup, efficiency)
 * Use paths without spaces (relative paths from the project root are fine).
 */
#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

#ifdef _WIN32
  #define POPEN  _popen
  #define PCLOSE _pclose
  #define SETENV(k, v) _putenv_s(k, v)
  #define BIN    "bin\\"
  #define MASKS  "results\\masks\\"
  #define EXE    ".exe"
  #define NULLDEV "nul"
  #define MKMASKS "mkdir results\\masks results\\benchmarks results\\summary 2>nul"
  #define RESDIR "results\\"
  #define SEP    "\\"
  #define MPIRUN "mpiexec -n"
#else
  #define POPEN  popen
  #define PCLOSE pclose
  #define SETENV(k, v) setenv(k, v, 1)
  #define BIN    "bin/"
  #define MASKS  "results/masks/"
  #define EXE    ""
  #define NULLDEV "/dev/null"
  #define MKMASKS "mkdir -p results/masks results/benchmarks results/summary"
  #define RESDIR "results/"
  #define SEP    "/"
  #define MPIRUN "mpirun --allow-run-as-root --oversubscribe --bind-to core -np"
#endif

#define MAXJOBS 64
typedef struct {
    char name[48];
    char cmd[512];      /* command without -r / -o */
    int workers;
    int omp_env;        /* >0: set OMP_NUM_THREADS before running */
    double total;       /* mean total time (s), filled after timing, <0 = failed */
} Job;

static Job jobs[MAXJOBS];
static int njobs = 0;

static int exists(const char *p) { FILE *f = fopen(p, "rb"); if (f) fclose(f); return f != NULL; }

static void add_job(const char *name, const char *cmd, int workers, int omp_env) {
    if (njobs >= MAXJOBS) return;
    strncpy(jobs[njobs].name, name, sizeof jobs[0].name - 1);
    strncpy(jobs[njobs].cmd, cmd, sizeof jobs[0].cmd - 1);
    jobs[njobs].workers = workers; jobs[njobs].omp_env = omp_env; jobs[njobs].total = -1;
    njobs++;
}

/* run a job; returns 1 and fills `line` with the CSV line the program printed on stdout */
static int run_job(const Job *j, int reps, int write_mask, char *line, size_t linelen) {
    char full[1200], buf[2048], num[16];
    FILE *p;
    line[0] = 0;
    /* Always set OMP_NUM_THREADS, otherwise the value of the previous job leaks
     * into the next one (e.g. the sequential runs after an auto_parallel run). */
    snprintf(num, sizeof num, "%d", j->omp_env > 0 ? j->omp_env : 1);
    SETENV("OMP_NUM_THREADS", num);
    if (write_mask)
        snprintf(full, sizeof full, "%s -r %d -o " MASKS "%s.bin 2>" NULLDEV, j->cmd, reps, j->name);
    else
        snprintf(full, sizeof full, "%s -r %d 2>" NULLDEV, j->cmd, reps);
    p = POPEN(full, "r");
    if (!p) return 0;
    while (fgets(buf, sizeof buf, p))
        if (isalpha((unsigned char)buf[0]) && strchr(buf, ','))   /* the CSV line */
            strncpy(line, buf, linelen - 1);
    PCLOSE(p);
    line[linelen - 1] = 0;
    return line[0] != 0;
}

/* field idx (0-based) of a CSV line as double; columns follow common.h's report() */
static double field(const char *line, int idx) {
    char tmp[2048], *t; int i = 0;
    strncpy(tmp, line, sizeof tmp - 1); tmp[sizeof tmp - 1] = 0;
    for (t = strtok(tmp, ",\r\n"); t; t = strtok(NULL, ",\r\n"), i++)
        if (i == idx) return atof(t);
    return -1;
}

int main(int argc, char **argv) {
    const char *data, *tag; int reps, T = 30, check = 0, th[16], nth = 0, i, k;
    char path[256], cmd[512], line[2048], name[48], *tok, tl[128];
    FILE *csv, *sum; double seq = -1;

    if (argc < 5) {
        fprintf(stderr, "usage: %s data.bin tag reps threads(1,2,4) [--check] [-T n]\n", argv[0]);
        return 1;
    }
    data = argv[1]; tag = argv[2]; reps = atoi(argv[3]);
    strncpy(tl, argv[4], sizeof tl - 1); tl[sizeof tl - 1] = 0;
    for (tok = strtok(tl, ","); tok && nth < 16; tok = strtok(NULL, ",")) th[nth++] = atoi(tok);
    for (i = 5; i < argc; i++) {
        if (!strcmp(argv[i], "--check")) check = 1;
        else if (!strcmp(argv[i], "-T") && i + 1 < argc) T = atoi(argv[++i]);
    }
    if (reps < 1) reps = 1;
    if (system(MKMASKS) != 0) { /* folder may already exist */ }

    /* ---- list the jobs that can run (missing executables are skipped) ---- */
    snprintf(path, sizeof path, BIN "sequential" EXE);
    if (!exists(path)) { fprintf(stderr, "missing %s - run build first\n", path); return 1; }
    snprintf(cmd, sizeof cmd, "%s %s -T %d", path, data, T);
    add_job("sequential", cmd, 1, 0);

    snprintf(path, sizeof path, BIN "auto_vec" EXE);
    if (exists(path)) { snprintf(cmd, sizeof cmd, "%s %s -T %d", path, data, T); add_job("auto_vec", cmd, 1, 0); }

    for (k = 0; k < 3; k++) {
        int n = (k == 0) ? 2 : (k == 1) ? 4 : 8, ok = 0;
        for (i = 0; i < nth; i++) if (th[i] == n) ok = 1;
        snprintf(path, sizeof path, BIN "auto_parallel_%d" EXE, n);
        if (ok && exists(path)) {
            snprintf(cmd, sizeof cmd, "%s %s -T %d", path, data, T);
            snprintf(name, sizeof name, "auto_parallel_%d", n);
            add_job(name, cmd, n, n);
        }
    }
    for (i = 0; i < nth; i++) {
        snprintf(path, sizeof path, BIN "openmp" EXE);
        if (exists(path)) {
            snprintf(cmd, sizeof cmd, "%s %s -t %d -T %d", path, data, th[i], T);
            snprintf(name, sizeof name, "openmp_%d", th[i]);
            add_job(name, cmd, th[i], 0);
        }
        snprintf(path, sizeof path, BIN "mpi" EXE);
        if (exists(path)) {
            snprintf(cmd, sizeof cmd, MPIRUN " %d %s %s -T %d", th[i], path, data, T);
            snprintf(name, sizeof name, "mpi_%d", th[i]);
            add_job(name, cmd, th[i], 0);
        }
    }
    snprintf(path, sizeof path, BIN "ispc" EXE);
    if (exists(path)) { snprintf(cmd, sizeof cmd, "%s %s -T %d", path, data, T); add_job("ispc", cmd, 1, 0); }
    for (i = 0; i < nth; i++) {
        snprintf(path, sizeof path, BIN "ispc_omp" EXE);
        if (th[i] > 1 && exists(path)) {
            snprintf(cmd, sizeof cmd, "%s %s -t %d -T %d", path, data, th[i], T);
            snprintf(name, sizeof name, "ispc_omp_%d", th[i]);
            add_job(name, cmd, th[i], 0);
        }
    }

    printf("%d versions found\n", njobs);

    /* ---- correctness: run once with -o, compare each mask file with sequential ---- */
    if (check) {
        char cp[256], cc[1024], out[512]; FILE *p;
        printf("\n=== correctness vs sequential ===\n");
        snprintf(cp, sizeof cp, BIN "compare_masks" EXE);
        if (!exists(cp)) fprintf(stderr, "missing %s\n", cp);
        for (i = 0; i < njobs; i++) {
            if (!run_job(&jobs[i], 1, 1, line, sizeof line)) { printf("%-20s FAILED TO RUN\n", jobs[i].name); continue; }
            if (i == 0) continue;
            snprintf(cc, sizeof cc, "%s " MASKS "sequential.bin " MASKS "%s.bin", cp, jobs[i].name);
            p = POPEN(cc, "r");
            out[0] = 0;
            if (p) { if (!fgets(out, sizeof out, p)) out[0] = 0; PCLOSE(p); }
            out[strcspn(out, "\r\n")] = 0;
            printf("%-20s %s\n", jobs[i].name, out[0] ? out : "compare failed");
        }
    }

    /* ---- timing ---- */
    snprintf(path, sizeof path, RESDIR "benchmarks" SEP "benchmarks_%s.csv", tag);
    csv = fopen(path, "w");
    if (!csv) { fprintf(stderr, "cannot write %s (does results/benchmarks exist?)\n", path); return 1; }
    fprintf(csv, "impl,workers,w,h,M,K,T,reps,bg_mean,bg_std,thr_mean,thr_std,comp_mean,comp_std,comm_mean,total_mean,total_std,fg_pixels\n");

    printf("\n=== timing (%d reps each) ===\n", reps);
    for (i = 0; i < njobs; i++) {
        if (run_job(&jobs[i], reps, 0, line, sizeof line)) {
            /* replace the program's own impl label by the job name, so every
             * row is unique (e.g. openmp_2 instead of openmp) */
            fprintf(csv, "%s%s", jobs[i].name, strchr(line, ','));
            jobs[i].total = field(line, 15);          /* total_mean */
            printf("ok   %-20s total %.6f s\n", jobs[i].name, jobs[i].total);
        } else printf("FAIL %s  (run it by hand to see the error)\n", jobs[i].name);
    }
    fclose(csv);
    seq = jobs[0].total;

    /* ---- summary: speedup = sequential total / this total, efficiency = speedup / workers ---- */
    snprintf(path, sizeof path, RESDIR "summary" SEP "summary_%s.csv", tag);
    sum = fopen(path, "w");
    printf("\n%-20s %8s %12s %10s %10s\n", "version", "workers", "total (s)", "speedup", "efficiency");
    if (sum) fprintf(sum, "impl,workers,total_mean_s,speedup,efficiency\n");
    for (i = 0; i < njobs; i++) {
        double sp, ef;
        if (jobs[i].total <= 0 || seq <= 0) continue;
        sp = seq / jobs[i].total; ef = sp / jobs[i].workers;
        printf("%-20s %8d %12.6f %10.2f %10.2f\n", jobs[i].name, jobs[i].workers, jobs[i].total, sp, ef);
        if (sum) fprintf(sum, "%s,%d,%.9f,%.4f,%.4f\n", jobs[i].name, jobs[i].workers, jobs[i].total, sp, ef);
    }
    if (sum) fclose(sum);
    printf("\nsaved " RESDIR "benchmarks" SEP "benchmarks_%s.csv and " RESDIR "summary" SEP "summary_%s.csv\n", tag, tag);
    return 0;
}
