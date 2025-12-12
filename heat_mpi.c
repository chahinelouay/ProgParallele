#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define IDX(i,j,nyg) ((i)*(nyg) + (j))

int main(int argc, char **argv) {
    int rank, size;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 4) {
        if (rank == 0) {
            fprintf(stderr, "Usage: %s Nx Ny nsteps\n", argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    int Nx = atoi(argv[1]);
    int Ny = atoi(argv[2]);
    int nsteps = atoi(argv[3]);

    int dims[2] = {0, 0};
    int periods[2] = {0, 0};
    MPI_Dims_create(size, 2, dims);

    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart_comm);

    int cart_rank;
    int coords[2];
    MPI_Comm_rank(cart_comm, &cart_rank);
    MPI_Cart_coords(cart_comm, cart_rank, 2, coords);

    int north, south, east, west;
    MPI_Cart_shift(cart_comm, 0, 1, &north, &south);
    MPI_Cart_shift(cart_comm, 1, 1, &west, &east);

    if (rank == 0) {
        printf("Using process grid dims = (%d x %d)\n", dims[0], dims[1]);
    }

    int px = dims[0];
    int py = dims[1];
    int rx = coords[0];
    int ry = coords[1];

    int base_nx = Nx / px;
    int rem_x   = Nx % px;
    int base_ny = Ny / py;
    int rem_y   = Ny % py;

    int local_nx = base_nx + (rx < rem_x ? 1 : 0);
    int local_ny = base_ny + (ry < rem_y ? 1 : 0);

    int offset_x = rx * base_nx + (rx < rem_x ? rx : rem_x);
    int offset_y = ry * base_ny + (ry < rem_y ? ry : rem_y);

    int nxg = local_nx + 2;
    int nyg = local_ny + 2;

    double *u     = (double *)calloc(nxg * nyg, sizeof(double));
    double *u_new = (double *)calloc(nxg * nyg, sizeof(double));
    if (!u || !u_new) {
        fprintf(stderr, "Rank %d: Error allocating arrays\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    for (int i = 0; i < nxg; i++) {
        for (int j = 0; j < nyg; j++) {
            u[IDX(i,j,nyg)] = 0.0;
        }
    }

    int cx = Nx / 2;
    int cy = Ny / 2;
    int R  = (Nx < Ny ? Nx : Ny) / 6;

    for (int i = 1; i <= local_nx; i++) {
        int gi = offset_x + (i - 1);
        for (int j = 1; j <= local_ny; j++) {
            int gj = offset_y + (j - 1);
            int dx = gi - cx;
            int dy = gj - cy;
            if (dx*dx + dy*dy <= R*R) {
                u[IDX(i, j, nyg)] = 1.0;
            }
        }
    }

    MPI_Request reqs[8];
    MPI_Status  stats[8];

    double *send_left  = (double *)malloc(local_nx * sizeof(double));
    double *send_right = (double *)malloc(local_nx * sizeof(double));
    double *recv_left  = (double *)malloc(local_nx * sizeof(double));
    double *recv_right = (double *)malloc(local_nx * sizeof(double));
    if (!send_left || !send_right || !recv_left || !recv_right) {
        fprintf(stderr, "Rank %d: Error allocating comm buffers\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    for (int step = 0; step < nsteps; step++) {
        int rcount = 0;

        if (north != MPI_PROC_NULL) {
            MPI_Isend(&u[IDX(1, 1, nyg)], local_ny, MPI_DOUBLE,
                      north, 0, cart_comm, &reqs[rcount++]);
            MPI_Irecv(&u[IDX(0, 1, nyg)], local_ny, MPI_DOUBLE,
                      north, 1, cart_comm, &reqs[rcount++]);
        }
        if (south != MPI_PROC_NULL) {
            MPI_Isend(&u[IDX(local_nx, 1, nyg)], local_ny, MPI_DOUBLE,
                      south, 1, cart_comm, &reqs[rcount++]);
            MPI_Irecv(&u[IDX(local_nx+1, 1, nyg)], local_ny, MPI_DOUBLE,
                      south, 0, cart_comm, &reqs[rcount++]);
        }

        for (int i = 0; i < local_nx; i++) {
            send_left[i]  = u[IDX(i+1, 1,         nyg)];
            send_right[i] = u[IDX(i+1, local_ny, nyg)];
        }

        if (west != MPI_PROC_NULL) {
            MPI_Isend(send_left,  local_nx, MPI_DOUBLE,
                      west, 2, cart_comm, &reqs[rcount++]);
            MPI_Irecv(recv_left,  local_nx, MPI_DOUBLE,
                      west, 3, cart_comm, &reqs[rcount++]);
        }
        if (east != MPI_PROC_NULL) {
            MPI_Isend(send_right, local_nx, MPI_DOUBLE,
                      east, 3, cart_comm, &reqs[rcount++]);
            MPI_Irecv(recv_right, local_nx, MPI_DOUBLE,
                      east, 2, cart_comm, &reqs[rcount++]);
        }

        MPI_Waitall(rcount, reqs, stats);

        if (west != MPI_PROC_NULL) {
            for (int i = 0; i < local_nx; i++) {
                u[IDX(i+1, 0, nyg)] = recv_left[i];
            }
        }
        if (east != MPI_PROC_NULL) {
            for (int i = 0; i < local_nx; i++) {
                u[IDX(i+1, local_ny+1, nyg)] = recv_right[i];
            }
        }

        for (int i = 1; i <= local_nx; i++) {
            for (int j = 1; j <= local_ny; j++) {
                u_new[IDX(i,j,nyg)] = 0.25 * (
                    u[IDX(i-1, j, nyg)] +
                    u[IDX(i+1, j, nyg)] +
                    u[IDX(i, j-1, nyg)] +
                    u[IDX(i, j+1, nyg)]
                );
            }
        }

        double *tmp = u;
        u = u_new;
        u_new = tmp;

        if (step % 50 == 0 && rank == 0) {
            printf("Step %d / %d done\n", step, nsteps);
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();
    double local_time = t1 - t0;
    double max_time;
    MPI_Reduce(&local_time, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Simulation finished.\n");
        printf("Max runtime across ranks = %f seconds\n", max_time);
    }

    int center_i = local_nx / 2;
    int center_j = local_ny / 2;
    double local_center = u[IDX(center_i+1, center_j+1, nyg)];
    printf("Rank %d (coords %d,%d) local center = %f\n",
           rank, coords[0], coords[1], local_center);

    char fname[64];
    snprintf(fname, sizeof(fname), "subdomain_%d.csv", rank);
    FILE *f = fopen(fname, "w");
    if (!f) {
        fprintf(stderr, "Rank %d: could not open %s for writing\n", rank, fname);
    } else {
        for (int i = 1; i <= local_nx; i++) {
            int gi = offset_x + (i - 1);
            for (int j = 1; j <= local_ny; j++) {
                int gj = offset_y + (j - 1);
                double T = u[IDX(i, j, nyg)];
                fprintf(f, "%d,%d,%f\n", gi, gj, T);
            }
        }
        fclose(f);
    }

    free(u);
    free(u_new);
    free(send_left);
    free(send_right);
    free(recv_left);
    free(recv_right);

    MPI_Comm_free(&cart_comm);
    MPI_Finalize();
    return 0;
}
