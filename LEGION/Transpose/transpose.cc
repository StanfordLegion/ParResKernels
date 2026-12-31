/*
Copyright (c) 2015, Intel Corporation

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

* Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above
      copyright notice, this list of conditions and the following
      disclaimer in the documentation and/or other materials provided
      with the distribution.
* Neither the name of Intel Corporation nor the names of its
      contributors may be used to endorse or promote products
      derived from this software without specific prior written
      permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
*/

/*******************************************************************

NAME:    transpose

PURPOSE: This program tests the efficiency with which a square matrix
         can be transposed and stored in another matrix. The matrices
         are distributed identically.

USAGE:   Program input is the number of threads per rank, the number of
         times to repeat the operation (iterations), and the matrix order:

         <progname> <# threads> <# iterations> <matrix order> [tile size]
                    [-warmup <# iterations>]

         Each rank has a block of the columns of both matrices and each
         block is divided into one strip of columns per thread.

         An optional parameter specifies the tile size used to divide the
         individual matrix blocks for improved cache and TLB performance.

         Another optional parameter specifies the number of untimed
         iterations to run first.

         The output consists of diagnostics to make sure the
         transpose worked and timing statistics.

HISTORY: Written by Abdullah Kayi, May 2015.
         Rewritten to use control replication with index launches over
         partitions of the columns and the rows, Dec 2026.

*******************************************************************/
#include "../../include/par-res-kern_legion.h"

#define EPSILON 1.e-8

enum TaskIDs {
  TASKID_TOPLEVEL = 1,
  TASKID_INITIALIZE,
  TASKID_TRANSPOSE,
  TASKID_INC,
  TASKID_CHECK,
};

enum FieldIDs {
  FID_A,
  FID_B,
};

// A point (i, j) of a matrix is row i of column j
enum PartitionIDs {
  PID_COLUMNS,      // strips of columns, colored by (rank, thread)
  PID_ROWS,         // strips of rows, colored by (rank, thread)
  PID_RANK_COLUMNS, // blocks of columns, colored by rank
  PID_RANK_ROWS,    // blocks of rows, colored by rank
};

enum TraceIDs {
  TRACEID_ITERATION,
};

struct TransposeArgs {
  int order;
  int tileSize;
  int numIterations;
};

template<PrivilegeMode MODE>
using Accessor = FieldAccessor<MODE, double, 2, coord_t,
                               Realm::AffineAccessor<double, 2, coord_t> >;

void top_level_task(const Task *task,
                    const std::vector<PhysicalRegion> &regions,
                    Context ctx, Runtime *runtime)
{
  int order;
  int num_ranks, threads;
  int iterations;
  int tileSize = 32;
  int warmupIterations = 2;

  /*********************************************************************
  ** read and test input parameters
  *********************************************************************/
  const InputArgs &inputs = Runtime::get_input_args();

  if (inputs.argc < 4)
    ERROR_EXIT("Usage: %s <# threads> <# iterations> <matrix order> "
               "[tile size] [-warmup <# iterations>]\n", *inputs.argv);

  threads = atoi(inputs.argv[1]);
  if (threads < 1)
    ERROR_EXIT("ERROR: threads must be >= 1 : %d \n", threads);

  iterations = atoi(inputs.argv[2]);
  if (iterations < 1)
    ERROR_EXIT("ERROR: iterations must be >= 1 : %d \n", iterations);

  order = atoi(inputs.argv[3]);
  if (order < 1)
    ERROR_EXIT("ERROR: Matrix Order must be greater than 0 : %d \n", order);

  // The arguments after the matrix order can also be flags
  if ((inputs.argc > 4) && (sscanf(inputs.argv[4], "%d", &tileSize) == 1))
  {
    /* a non-positive tile size means no tiling of the local transpose */
    if (tileSize <= 0) tileSize = order;
  }

  for (int idx = 4; idx < inputs.argc - 1; ++idx)
    if (strcmp(inputs.argv[idx], "-warmup") == 0)
      warmupIterations = atoi(inputs.argv[++idx]);
  if (warmupIterations < 0)
    ERROR_EXIT("ERROR: warmup iterations must be >= 0 : %d \n",
               warmupIterations);

  num_ranks = runtime->select_tunable_value(ctx,
      DefaultMapper::DEFAULT_TUNABLE_NODE_COUNT).get_result<size_t>();

  if (threads > order / num_ranks)
    ERROR_EXIT("ERROR: matrix order %d should be at least # ranks %d "
               "times # threads %d\n", order, num_ranks, threads);

  LEGION_PRINT_ONCE(runtime, ctx, stdout,
      "Parallel Research Kernels version %s\n"
      "Legion matrix transpose: B = A^T\n"
      "Number of ranks      = %d\n"
      "Number of threads    = %d\n"
      "Matrix order         = %d\n"
      "Number of iterations = %d\n",
      PRKVERSION, num_ranks, threads, order, iterations);
  if (tileSize < order)
  {
    LEGION_PRINT_ONCE(runtime, ctx, stdout,
        "Tile size            = %d\n", tileSize);
  }
  else
  {
    LEGION_PRINT_ONCE(runtime, ctx, stdout, "Untiled\n");
  }

  /*********************************************************************
  ** Create the matrices and their partitions
  *********************************************************************/
  const Rect<2> launchRect(Point<2>(0, 0),
                           Point<2>(num_ranks - 1, threads - 1));
  const Rect<1> rankRect(0, num_ranks - 1);

  std::map<DomainPoint, Domain> columns, rows, rankColumns, rankRows;
  for (int rank = 0; rank < num_ranks; ++rank)
  {
    const Rect<1> block = split(order, num_ranks, rank);
    rankColumns[Point<1>(rank)] = Rect<2>(Point<2>(0, block.lo[0]),
                                          Point<2>(order - 1, block.hi[0]));
    rankRows[Point<1>(rank)] = Rect<2>(Point<2>(block.lo[0], 0),
                                       Point<2>(block.hi[0], order - 1));

    const int size = block.hi[0] - block.lo[0] + 1;
    for (int thread = 0; thread < threads; ++thread)
    {
      const Rect<1> strip = split(size, threads, thread);
      const coord_t lo = block.lo[0] + strip.lo[0];
      const coord_t hi = block.lo[0] + strip.hi[0];
      columns[Point<2>(rank, thread)] = Rect<2>(Point<2>(0, lo),
                                                Point<2>(order - 1, hi));
      rows[Point<2>(rank, thread)] = Rect<2>(Point<2>(lo, 0),
                                             Point<2>(hi, order - 1));
    }
  }

  IndexSpace is = runtime->create_index_space(ctx,
      Rect<2>(Point<2>(0, 0), Point<2>(order - 1, order - 1)));
  IndexSpace launchSpace = runtime->create_index_space(ctx, launchRect);
  IndexSpace rankSpace = runtime->create_index_space(ctx, rankRect);

  IndexPartition columnIp = runtime->create_partition_by_domain(ctx, is,
      columns, launchSpace, false/*intersect*/, LEGION_DISJOINT_COMPLETE_KIND,
      PID_COLUMNS);
  IndexPartition rowIp = runtime->create_partition_by_domain(ctx, is,
      rows, launchSpace, false/*intersect*/, LEGION_DISJOINT_COMPLETE_KIND,
      PID_ROWS);
  // These partitions are only used by the mapper
  runtime->create_partition_by_domain(ctx, is, rankColumns, rankSpace,
      false/*intersect*/, LEGION_DISJOINT_COMPLETE_KIND, PID_RANK_COLUMNS);
  runtime->create_partition_by_domain(ctx, is, rankRows, rankSpace,
      false/*intersect*/, LEGION_DISJOINT_COMPLETE_KIND, PID_RANK_ROWS);

  FieldSpace fs = runtime->create_field_space(ctx);
  {
    FieldAllocator allocator = runtime->create_field_allocator(ctx, fs);
    allocator.allocate_field(sizeof(double), FID_A);
    allocator.allocate_field(sizeof(double), FID_B);
  }
  LogicalRegion lr = runtime->create_logical_region(ctx, is, fs);
  LogicalPartition columnLp = runtime->get_logical_partition(ctx, lr, columnIp);
  LogicalPartition rowLp = runtime->get_logical_partition(ctx, lr, rowIp);

  /*********************************************************************
  ** Initialize the matrices
  *********************************************************************/
  TransposeArgs args;
  args.order = order;
  args.tileSize = tileSize;
  args.numIterations = iterations + warmupIterations;
  const TaskArgument taskArg(&args, sizeof(args));
  const ArgumentMap argMap;

  {
    IndexLauncher initLauncher(TASKID_INITIALIZE, launchSpace, taskArg, argMap);
    initLauncher.add_region_requirement(
        RegionRequirement(columnLp, 0, WRITE_DISCARD, EXCLUSIVE, lr));
    initLauncher.add_field(0, FID_A);
    initLauncher.add_field(0, FID_B);
    runtime->execute_index_space(ctx, initLauncher);
  }

  /*********************************************************************
  ** Run the transpose
  *********************************************************************/
  // Every thread adds the transpose of its strip of rows of A to its strip
  // of columns of B. The rows cross the columns of all the ranks.
  IndexLauncher transposeLauncher(TASKID_TRANSPOSE, launchSpace, taskArg,
                                  argMap);
  transposeLauncher.add_region_requirement(
      RegionRequirement(rowLp, 0, READ_ONLY, EXCLUSIVE, lr));
  transposeLauncher.add_field(0, FID_A);
  transposeLauncher.add_region_requirement(
      RegionRequirement(columnLp, 0, READ_WRITE, EXCLUSIVE, lr));
  transposeLauncher.add_field(1, FID_B);

  IndexLauncher incLauncher(TASKID_INC, launchSpace, taskArg, argMap);
  incLauncher.add_region_requirement(
      RegionRequirement(columnLp, 0, READ_WRITE, EXCLUSIVE, lr));
  incLauncher.add_field(0, FID_A);

  Future tsStart;
  for (int iter = 0; iter < args.numIterations; ++iter)
  {
    // Start the timer once all the warmup iterations are done
    if (iter == warmupIterations)
      tsStart = runtime->get_current_time_in_microseconds(ctx,
          runtime->issue_execution_fence(ctx));

    runtime->begin_trace(ctx, TRACEID_ITERATION);
    runtime->execute_index_space(ctx, transposeLauncher);
    runtime->execute_index_space(ctx, incLauncher);
    runtime->end_trace(ctx, TRACEID_ITERATION);
  }
  Future tsEnd = runtime->get_current_time_in_microseconds(ctx,
      runtime->issue_execution_fence(ctx));

  const double avgTime = 1.0E-06 *
    (tsEnd.get_result<long long>() - tsStart.get_result<long long>()) /
    iterations;

  /*********************************************************************
  ** Analyze and output results
  *********************************************************************/
  double abserr;
  {
    IndexLauncher checkLauncher(TASKID_CHECK, launchSpace, taskArg, argMap);
    checkLauncher.add_region_requirement(
        RegionRequirement(columnLp, 0, READ_ONLY, EXCLUSIVE, lr));
    checkLauncher.add_field(0, FID_B);
    abserr = runtime->execute_index_space(ctx, checkLauncher,
        SumReduction<double>::REDOP_ID).get_result<double>();
  }

  runtime->destroy_logical_region(ctx, lr);
  runtime->destroy_field_space(ctx, fs);
  runtime->destroy_index_space(ctx, is);
  runtime->destroy_index_space(ctx, rankSpace);
  runtime->destroy_index_space(ctx, launchSpace);

  /* written so that NaN is an error */
  if (!(abserr < EPSILON))
    ERROR_EXIT("ERROR: Aggregate squared error %lf exceeds threshold %e\n",
               abserr, EPSILON);

  LEGION_PRINT_ONCE(runtime, ctx, stdout, "Solution validates\n");
#ifdef VERBOSE
  LEGION_PRINT_ONCE(runtime, ctx, stdout, "Squared errors: %f \n", abserr);
#endif

  const double bytes = 2.0 * sizeof(double) * order * order;
  LEGION_PRINT_ONCE(runtime, ctx, stdout,
      "Rate (MB/s): %lf Avg time (s): %lf\n",
      1.0E-06 * bytes / avgTime, avgTime);
}

// The value that a point of A starts with
static inline double initial_value(coord_t row, coord_t column, int order)
{
  return (double)order * column + row;
}

void init_task(const Task *task,
               const std::vector<PhysicalRegion> &regions,
               Context ctx, Runtime *runtime)
{
  const Accessor<LEGION_WRITE_DISCARD> accA(regions[0], FID_A);
  const Accessor<LEGION_WRITE_DISCARD> accB(regions[0], FID_B);
  const int order = ((const TransposeArgs*)task->args)->order;
  const Rect<2> rect = regions[0].get_bounds<2, coord_t>().bounds;

  for (PointInRectIterator<2> pir(rect); pir(); pir++)
  {
    accA[*pir] = initial_value(pir[0], pir[1], order);
    accB[*pir] = 0.0;
  }
}

static inline void transpose(const double* RESTRICT a, double* RESTRICT b,
                             coord_t strideA, coord_t strideB,
                             coord_t rows, coord_t columns, coord_t tileSize)
{
  for (coord_t jt = 0; jt < columns; jt += tileSize)
    for (coord_t it = 0; it < rows; it += tileSize)
      for (coord_t j = jt; j < MIN(columns, jt + tileSize); ++j)
        for (coord_t i = it; i < MIN(rows, it + tileSize); ++i)
          b[i + j * strideB] += a[j + i * strideA];
}

void transpose_task(const Task *task,
                    const std::vector<PhysicalRegion> &regions,
                    Context ctx, Runtime *runtime)
{
  const Accessor<LEGION_READ_ONLY> accA(regions[0], FID_A);
  const Accessor<LEGION_READ_WRITE> accB(regions[1], FID_B);
  const Rect<2> rectA = regions[0].get_bounds<2, coord_t>().bounds;
  const Rect<2> rectB = regions[1].get_bounds<2, coord_t>().bounds;

  // get raw pointers
  size_t stridesA[2], stridesB[2];
  const double* a = accA.ptr(rectA, stridesA);
  double* b = accB.ptr(rectB, stridesB);
  assert((stridesA[0] == 1) && (stridesB[0] == 1));

  transpose(a, b, stridesA[1], stridesB[1],
            rectB.hi[0] - rectB.lo[0] + 1, rectB.hi[1] - rectB.lo[1] + 1,
            ((const TransposeArgs*)task->args)->tileSize);
}

void inc_task(const Task *task,
              const std::vector<PhysicalRegion> &regions,
              Context ctx, Runtime *runtime)
{
  const Accessor<LEGION_READ_WRITE> acc(regions[0], FID_A);
  const Rect<2> rect = regions[0].get_bounds<2, coord_t>().bounds;

  size_t strides[2];
  double* a = acc.ptr(rect, strides);
  assert(strides[0] == 1);
  const coord_t rows = rect.hi[0] - rect.lo[0] + 1;
  const coord_t columns = rect.hi[1] - rect.lo[1] + 1;

  for (coord_t j = 0; j < columns; ++j)
    for (coord_t i = 0; i < rows; ++i)
      a[i + j * strides[1]] += 1.0;
}

double check_task(const Task *task,
                  const std::vector<PhysicalRegion> &regions,
                  Context ctx, Runtime *runtime)
{
  const Accessor<LEGION_READ_ONLY> acc(regions[0], FID_B);
  const TransposeArgs *args = (const TransposeArgs*)task->args;
  const Rect<2> rect = regions[0].get_bounds<2, coord_t>().bounds;

  // A is incremented after every iteration
  const double iterations = args->numIterations;
  const double addit = iterations * (iterations - 1.0) / 2.0;

  double abserr = 0.0;
  for (PointInRectIterator<2> pir(rect); pir(); pir++)
    abserr += ABS(acc[*pir] -
        (initial_value(pir[1], pir[0], args->order) * iterations + addit));
  return abserr;
}

static void register_mappers(Machine machine, Runtime *runtime,
                             const std::set<Processor> &local_procs)
{
  std::map<Color, Color> rankPartitions;
  rankPartitions[PID_COLUMNS] = PID_RANK_COLUMNS;
  rankPartitions[PID_ROWS] = PID_RANK_ROWS;

  for (std::set<Processor>::const_iterator it = local_procs.begin();
        it != local_procs.end(); it++)
  {
    RankMapper* mapper = new RankMapper(runtime->get_mapper_runtime(),
        machine, *it, "transpose_mapper", rankPartitions);
    runtime->replace_default_mapper(mapper, *it);
  }
}

int main(int argc, char **argv)
{
  Runtime::set_top_level_task_id(TASKID_TOPLEVEL);
  {
    TaskVariantRegistrar registrar(TASKID_TOPLEVEL, "top_level");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_inner();
    registrar.set_replicable();
    Runtime::preregister_task_variant<top_level_task>(registrar, "top_level");
  }
  {
    TaskVariantRegistrar registrar(TASKID_INITIALIZE, "init");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<init_task>(registrar, "init");
  }
  {
    TaskVariantRegistrar registrar(TASKID_TRANSPOSE, "transpose");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<transpose_task>(registrar, "transpose");
  }
  {
    TaskVariantRegistrar registrar(TASKID_INC, "inc");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<inc_task>(registrar, "inc");
  }
  {
    TaskVariantRegistrar registrar(TASKID_CHECK, "check");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<double, check_task>(registrar, "check");
  }

  Runtime::preregister_sharding_functor(RankShardingFunctor::ID,
                                        new RankShardingFunctor());
  Runtime::add_registration_callback(register_mappers);
  return Runtime::start(argc, argv);
}
