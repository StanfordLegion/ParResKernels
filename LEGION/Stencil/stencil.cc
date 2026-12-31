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

NAME:    stencil

PURPOSE: This program tests the efficiency with which a space-invariant,
         linear, symmetric filter (stencil) can be applied to a square
         grid or image.

USAGE:   The program takes as input the linear dimension of the grid,
         and the number of iterations on the grid

         <progname> <# threads> <# iterations> <array dimension>
                    [-warmup <# iterations>]

         The grid is divided into one tile per rank and each tile is
         divided into one strip per thread.

         An optional parameter specifies the number of untimed iterations
         to run first.

         The output consists of diagnostics to make sure the
         algorithm worked, and of timing statistics.

HISTORY: Written by Abdullah Kayi, May 2015.
         Completely rewritten by Wonchan Lee, Apr 2016.
         Rewritten to use control replication with index launches over
         a halo partition, Dec 2026.

*******************************************************************/
#include "../../include/par-res-kern_legion.h"

#define DOUBLE

#ifdef DOUBLE
  #define DTYPE   double
  #define EPSILON 1.e-8
  #define COEFX   1.0
  #define COEFY   1.0
  #define FSTR    "%lf"
#else
  #define DTYPE   float
  #define EPSILON 0.0001f
  #define COEFX   1.0f
  #define COEFY   1.0f
  #define FSTR    "%f"
#endif

enum TaskIDs {
  TASKID_TOPLEVEL = 1,
  TASKID_WEIGHT_INITIALIZE,
  TASKID_INITIALIZE,
  TASKID_STENCIL,
  TASKID_INC,
  TASKID_CHECK,
};

enum FieldIDs {
  FID_IN,
  FID_OUT,
  FID_WEIGHT,
};

enum PartitionIDs {
  PID_STRIPS,      // disjoint strips, colored by (tile, thread)
  PID_STRIP_HALOS, // strips and the points around them, by (tile, thread)
  PID_TILE_HALOS,  // tiles and the points around them, colored by tile
};

enum TraceIDs {
  TRACEID_ITERATION,
};

struct StencilArgs {
  int n;
  int numIterations;
};

template<PrivilegeMode MODE>
using Accessor = FieldAccessor<MODE, DTYPE, 2, coord_t,
                               Realm::AffineAccessor<DTYPE, 2, coord_t> >;

static Rect<2> addHalo(const Rect<2> &rect, const Rect<2> &grid)
{
  const Point<2> radius(RADIUS, RADIUS);
  return Rect<2>(rect.lo - radius, rect.hi + radius).intersection(grid);
}

void top_level_task(const Task *task,
                    const std::vector<PhysicalRegion> &regions,
                    Context ctx, Runtime *runtime)
{
  int n;
  int Num_procsx, Num_procsy, num_ranks, threads;
  int iterations;
  int warmupIterations = 2;

  /*********************************************************************
  ** read and test input parameters
  *********************************************************************/
  const InputArgs &inputs = Runtime::get_input_args();

  if (inputs.argc < 4)
    ERROR_EXIT("Usage: %s <# threads> <# iterations> <array dimension> "
               "[-warmup <# iterations>]\n", *inputs.argv);

  threads = atoi(inputs.argv[1]);
  if (threads <= 0)
    ERROR_EXIT("ERROR: Number of THREADS must be > 0 : %d \n", threads);

  iterations = atoi(inputs.argv[2]);
  if (iterations < 1)
    ERROR_EXIT("ERROR: iterations must be >= 1 : %d \n", iterations);

  n = atoi(inputs.argv[3]);
  if (n <= 0)
    ERROR_EXIT("ERROR: Matrix Order must be greater than 0 : %d \n", n);

  for (int idx = 4; idx < inputs.argc - 1; ++idx)
    if (strcmp(inputs.argv[idx], "-warmup") == 0)
      warmupIterations = atoi(inputs.argv[++idx]);
  if (warmupIterations < 0)
    ERROR_EXIT("ERROR: warmup iterations must be >= 0 : %d \n",
               warmupIterations);

  if (RADIUS < 1)
    ERROR_EXIT("ERROR: Stencil radius %d should be positive\n", RADIUS);

  if (2 * RADIUS + 1 > n)
    ERROR_EXIT("ERROR: Stencil radius %d exceeds grid size %d\n", RADIUS, n);

  num_ranks = runtime->select_tunable_value(ctx,
      DefaultMapper::DEFAULT_TUNABLE_NODE_COUNT).get_result<size_t>();

  /* determine best way to create a 2D grid of ranks (closest to square)        */
  factor(num_ranks, &Num_procsx, &Num_procsy);

  if ((Num_procsx > n) || (threads > n / Num_procsy))
    ERROR_EXIT("ERROR: Grid size %d is too small for %d/%d tiles in the "
               "x/y-direction with %d threads each\n",
               n, Num_procsx, Num_procsy, threads);

  LEGION_PRINT_ONCE(runtime, ctx, stdout,
      "Parallel Research Kernels Version %s\n"
      "Legion Stencil Execution on 2D grid\n"
      "Number of ranks        = %d\n"
      "Grid size              = %d\n"
      "Number of threads      = %d\n"
      "Radius of stencil      = %d\n"
      "Data type              = %s precision\n"
      "Number of iterations   = %d\n"
      "Tiles in x/y-direction = %d/%d\n",
      PRKVERSION, num_ranks, n, threads, RADIUS,
      (sizeof(DTYPE) == sizeof(double)) ? "double" : "single",
      iterations, Num_procsx, Num_procsy);

  /*********************************************************************
  ** Create the grid and its partitions
  *********************************************************************/
  const Rect<2> gridRect(Point<2>(0, 0), Point<2>(n - 1, n - 1));
  const Rect<1> tileRect(0, num_ranks - 1);
  const Rect<2> launchRect(Point<2>(0, 0),
                           Point<2>(num_ranks - 1, threads - 1));

  std::map<DomainPoint, Domain> strips, stripHalos, tileHalos;
  for (int rank = 0; rank < num_ranks; ++rank)
  {
    const Rect<1> tileX = split(n, Num_procsx, rank % Num_procsx);
    const Rect<1> tileY = split(n, Num_procsy, rank / Num_procsx);
    const Rect<2> tile(Point<2>(tileX.lo[0], tileY.lo[0]),
                       Point<2>(tileX.hi[0], tileY.hi[0]));
    tileHalos[Point<1>(rank)] = addHalo(tile, gridRect);

    const int sizeY = tileY.hi[0] - tileY.lo[0] + 1;
    for (int thread = 0; thread < threads; ++thread)
    {
      const Rect<1> stripY = split(sizeY, threads, thread);
      const Rect<2> strip(
          Point<2>(tile.lo[0], tile.lo[1] + stripY.lo[0]),
          Point<2>(tile.hi[0], tile.lo[1] + stripY.hi[0]));
      strips[Point<2>(rank, thread)] = strip;
      stripHalos[Point<2>(rank, thread)] = addHalo(strip, gridRect);
    }
  }

  IndexSpace is = runtime->create_index_space(ctx, gridRect);
  IndexSpace launchSpace = runtime->create_index_space(ctx, launchRect);
  IndexSpace tileSpace = runtime->create_index_space(ctx, tileRect);

  IndexPartition stripIp = runtime->create_partition_by_domain(ctx, is, strips,
      launchSpace, false/*intersect*/, LEGION_DISJOINT_COMPLETE_KIND,
      PID_STRIPS);
  IndexPartition stripHaloIp = runtime->create_partition_by_domain(ctx, is,
      stripHalos, launchSpace, false/*intersect*/,
      LEGION_COMPUTE_COMPLETE_KIND, PID_STRIP_HALOS);
  // This partition is only used by the mapper
  runtime->create_partition_by_domain(ctx, is, tileHalos, tileSpace,
      false/*intersect*/, LEGION_COMPUTE_COMPLETE_KIND, PID_TILE_HALOS);

  FieldSpace fs = runtime->create_field_space(ctx);
  {
    FieldAllocator allocator = runtime->create_field_allocator(ctx, fs);
    allocator.allocate_field(sizeof(DTYPE), FID_IN);
    allocator.allocate_field(sizeof(DTYPE), FID_OUT);
  }
  LogicalRegion lr = runtime->create_logical_region(ctx, is, fs);
  LogicalPartition stripLp = runtime->get_logical_partition(ctx, lr, stripIp);
  LogicalPartition stripHaloLp =
    runtime->get_logical_partition(ctx, lr, stripHaloIp);

  // create a logical region for weights
  IndexSpace weightIs = runtime->create_index_space(ctx,
      Rect<2>(Point<2>(-RADIUS, -RADIUS), Point<2>(RADIUS, RADIUS)));
  FieldSpace weightFs = runtime->create_field_space(ctx);
  {
    FieldAllocator allocator = runtime->create_field_allocator(ctx, weightFs);
    allocator.allocate_field(sizeof(DTYPE), FID_WEIGHT);
  }
  LogicalRegion weightLr =
    runtime->create_logical_region(ctx, weightIs, weightFs);

  /*********************************************************************
  ** Initialize the weights and the fields
  *********************************************************************/
  StencilArgs stencilArgs;
  stencilArgs.n = n;
  stencilArgs.numIterations = iterations + warmupIterations;
  const TaskArgument taskArg(&stencilArgs, sizeof(StencilArgs));
  const ArgumentMap argMap;

  {
    TaskLauncher weightInitLauncher(TASKID_WEIGHT_INITIALIZE, TaskArgument());
    weightInitLauncher.add_region_requirement(
        RegionRequirement(weightLr, WRITE_DISCARD, EXCLUSIVE, weightLr));
    weightInitLauncher.add_field(0, FID_WEIGHT);
    runtime->execute_task(ctx, weightInitLauncher);
  }

  {
    IndexLauncher initLauncher(TASKID_INITIALIZE, launchSpace, taskArg, argMap);
    initLauncher.add_region_requirement(
        RegionRequirement(stripLp, 0, WRITE_DISCARD, EXCLUSIVE, lr));
    initLauncher.add_field(0, FID_IN);
    initLauncher.add_field(0, FID_OUT);
    runtime->execute_index_space(ctx, initLauncher);
  }

  /*********************************************************************
  ** Run the stencil
  *********************************************************************/
  IndexLauncher stencilLauncher(TASKID_STENCIL, launchSpace, taskArg, argMap);
  stencilLauncher.add_region_requirement(
      RegionRequirement(stripHaloLp, 0, READ_ONLY, EXCLUSIVE, lr));
  stencilLauncher.add_field(0, FID_IN);
  stencilLauncher.add_region_requirement(
      RegionRequirement(stripLp, 0, READ_WRITE, EXCLUSIVE, lr));
  stencilLauncher.add_field(1, FID_OUT);
  stencilLauncher.add_region_requirement(
      RegionRequirement(weightLr, 0, READ_ONLY, EXCLUSIVE, weightLr));
  stencilLauncher.add_field(2, FID_WEIGHT);

  IndexLauncher incLauncher(TASKID_INC, launchSpace, taskArg, argMap);
  incLauncher.add_region_requirement(
      RegionRequirement(stripLp, 0, READ_WRITE, EXCLUSIVE, lr));
  incLauncher.add_field(0, FID_IN);

  Future tsStart;
  for (int iter = 0; iter < stencilArgs.numIterations; ++iter)
  {
    // Start the timer once all the warmup iterations are done
    if (iter == warmupIterations)
      tsStart = runtime->get_current_time_in_microseconds(ctx,
          runtime->issue_execution_fence(ctx));

    runtime->begin_trace(ctx, TRACEID_ITERATION);
    runtime->execute_index_space(ctx, stencilLauncher);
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
  double abserr = 0.0;
#ifndef NO_TASK_BODY
  {
    IndexLauncher checkLauncher(TASKID_CHECK, launchSpace, taskArg, argMap);
    checkLauncher.add_region_requirement(
        RegionRequirement(stripLp, 0, READ_ONLY, EXCLUSIVE, lr));
    checkLauncher.add_field(0, FID_OUT);
    abserr = runtime->execute_index_space(ctx, checkLauncher,
        SumReduction<double>::REDOP_ID).get_result<double>();
  }
#endif

  runtime->destroy_logical_region(ctx, weightLr);
  runtime->destroy_field_space(ctx, weightFs);
  runtime->destroy_index_space(ctx, weightIs);
  runtime->destroy_logical_region(ctx, lr);
  runtime->destroy_field_space(ctx, fs);
  runtime->destroy_index_space(ctx, is);
  runtime->destroy_index_space(ctx, tileSpace);
  runtime->destroy_index_space(ctx, launchSpace);

  /* written so that NaN is an error */
  if (!(abserr < EPSILON))
    ERROR_EXIT("ERROR: Squared error %lf exceeds threshold %e\n",
               abserr, EPSILON);

  LEGION_PRINT_ONCE(runtime, ctx, stdout, "Solution validates\n");
#ifdef VERBOSE
  LEGION_PRINT_ONCE(runtime, ctx, stdout, "Squared errors: %f \n", abserr);
#endif

  int stencil_size = 4 * RADIUS + 1;
  unsigned long active_points =
    (unsigned long)(n - 2 * RADIUS) * (n - 2 * RADIUS);
  double flops = (DTYPE) (2 * stencil_size + 1) * active_points;

  LEGION_PRINT_ONCE(runtime, ctx, stdout,
      "Rate (MFlops/s): " FSTR "  Avg time (s): %lf\n",
      1.0E-06 * flops / avgTime, avgTime);
}

void init_weight_task(const Task *task,
                      const std::vector<PhysicalRegion> &regions,
                      Context ctx, Runtime *runtime)
{
#ifndef NO_TASK_BODY
  const Accessor<LEGION_WRITE_DISCARD> acc(regions[0], FID_WEIGHT);
  const Rect<2> rect = regions[0].get_bounds<2, coord_t>().bounds;

  for (PointInRectIterator<2> pir(rect); pir(); pir++)
  {
    const coord_t xx = pir[0];
    const coord_t yy = pir[1];

    if ((yy == 0) && (xx != 0))
      acc[*pir] = (DTYPE) (1.0 / (2.0 * xx * RADIUS));
    else if ((xx == 0) && (yy != 0))
      acc[*pir] = (DTYPE) (1.0 / (2.0 * yy * RADIUS));
    else
      acc[*pir] = (DTYPE) 0.0;
  }
#endif
}

void init_field_task(const Task *task,
                     const std::vector<PhysicalRegion> &regions,
                     Context ctx, Runtime *runtime)
{
#ifndef NO_TASK_BODY
  const Accessor<LEGION_WRITE_DISCARD> inputAcc(regions[0], FID_IN);
  const Accessor<LEGION_WRITE_DISCARD> outputAcc(regions[0], FID_OUT);
  const Rect<2> rect = regions[0].get_bounds<2, coord_t>().bounds;

  for (PointInRectIterator<2> pir(rect); pir(); pir++)
  {
    inputAcc[*pir] = COEFY * pir[1] + COEFX * pir[0];
    outputAcc[*pir] = (DTYPE) 0.0;
  }
#endif
}

inline void stencil(const DTYPE* RESTRICT inputPtr,
                    DTYPE* RESTRICT outputPtr,
                    const DTYPE* RESTRICT weightPtr,
                    coord_t inputOffsetY, coord_t outputOffsetY,
                    coord_t sizeX, coord_t sizeY)
{
#define IN(i, j)     inputPtr[(j) * inputOffsetY + i]
#define OUT(i, j)    outputPtr[(j) * outputOffsetY + i]
#define WEIGHT(i, j) weightPtr[(j + RADIUS) * (2 * RADIUS + 1) + (i + RADIUS)]
  for (coord_t j = 0; j < sizeY; ++j)
    for (coord_t i = 0; i < sizeX; ++i)
    {
      for (coord_t jj = -RADIUS; jj <= RADIUS; jj++)
        OUT(i, j) += WEIGHT(0, jj) * IN(i, j + jj);
      for (coord_t ii = -RADIUS; ii < 0; ii++)
        OUT(i, j) += WEIGHT(ii, 0) * IN(i + ii, j);
      for (coord_t ii = 1; ii <= RADIUS; ii++)
        OUT(i, j) += WEIGHT(ii, 0) * IN(i + ii, j);
    }
#undef IN
#undef OUT
#undef WEIGHT
}

void stencil_task(const Task *task,
                  const std::vector<PhysicalRegion> &regions,
                  Context ctx, Runtime *runtime)
{
#ifndef NO_TASK_BODY
  const Accessor<LEGION_READ_ONLY> inputAcc(regions[0], FID_IN);
  const Accessor<LEGION_READ_WRITE> outputAcc(regions[1], FID_OUT);
  const Accessor<LEGION_READ_ONLY> weightAcc(regions[2], FID_WEIGHT);

  // Only points at least RADIUS away from the edges of the grid are updated
  const int n = ((const StencilArgs*)task->args)->n;
  const Rect<2> interior(Point<2>(RADIUS, RADIUS),
                         Point<2>(n - RADIUS - 1, n - RADIUS - 1));
  const Rect<2> rect =
    regions[1].get_bounds<2, coord_t>().bounds.intersection(interior);
  if (rect.empty()) return;

  // get raw pointers
  size_t inputStrides[2], outputStrides[2];
  const DTYPE* inputPtr = inputAcc.ptr(rect, inputStrides);
  DTYPE* outputPtr = outputAcc.ptr(rect, outputStrides);
  const DTYPE* weightPtr =
    weightAcc.ptr(regions[2].get_bounds<2, coord_t>().bounds);
  assert((inputStrides[0] == 1) && (outputStrides[0] == 1));

  stencil(inputPtr, outputPtr, weightPtr, inputStrides[1], outputStrides[1],
          rect.hi[0] - rect.lo[0] + 1, rect.hi[1] - rect.lo[1] + 1);
#endif
}

void inc_field_task(const Task *task,
                    const std::vector<PhysicalRegion> &regions,
                    Context ctx, Runtime *runtime)
{
#ifndef NO_TASK_BODY
  const Accessor<LEGION_READ_WRITE> acc(regions[0], FID_IN);
  const Rect<2> rect = regions[0].get_bounds<2, coord_t>().bounds;

  size_t strides[2];
  DTYPE* ptr = acc.ptr(rect, strides);
  assert(strides[0] == 1);
  const coord_t offsetY = strides[1];
  const coord_t sizeX = rect.hi[0] - rect.lo[0] + 1;
  const coord_t sizeY = rect.hi[1] - rect.lo[1] + 1;

#define IN(i, j) ptr[(j) * offsetY + i]
  for (coord_t j = 0; j < sizeY; ++j)
    for (coord_t i = 0; i < sizeX; ++i)
      IN(i, j) += 1.0;
#undef IN
#endif
}

double check_task(const Task *task,
                  const std::vector<PhysicalRegion> &regions,
                  Context ctx, Runtime *runtime)
{
  double abserr = 0.0;
#ifndef NO_TASK_BODY
  const Accessor<LEGION_READ_ONLY> acc(regions[0], FID_OUT);

  const StencilArgs *args = (const StencilArgs*)task->args;
  const int n = args->n;
  const DTYPE norm = args->numIterations * (COEFX + COEFY);
  const Rect<2> interior(Point<2>(RADIUS, RADIUS),
                         Point<2>(n - RADIUS - 1, n - RADIUS - 1));
  const Rect<2> rect =
    regions[0].get_bounds<2, coord_t>().bounds.intersection(interior);

  for (PointInRectIterator<2> pir(rect); pir(); pir++)
    abserr += ABS(acc[*pir] - norm);
#endif
  return abserr;
}

static void register_mappers(Machine machine, Runtime *runtime,
                             const std::set<Processor> &local_procs)
{
  // Use one instance of the tile and its halo for all the strips of a tile
  // so that the only points that are copied are those from other tiles
  std::map<Color, Color> rankPartitions;
  rankPartitions[PID_STRIPS] = PID_TILE_HALOS;
  rankPartitions[PID_STRIP_HALOS] = PID_TILE_HALOS;

  for (std::set<Processor>::const_iterator it = local_procs.begin();
        it != local_procs.end(); it++)
  {
    RankMapper* mapper = new RankMapper(runtime->get_mapper_runtime(),
        machine, *it, "stencil_mapper", rankPartitions);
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
    TaskVariantRegistrar registrar(TASKID_WEIGHT_INITIALIZE, "init_weight");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<init_weight_task>(registrar,
                                                        "init_weight");
  }
  {
    TaskVariantRegistrar registrar(TASKID_INITIALIZE, "init");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<init_field_task>(registrar, "init");
  }
  {
    TaskVariantRegistrar registrar(TASKID_STENCIL, "stencil");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<stencil_task>(registrar, "stencil");
  }
  {
    TaskVariantRegistrar registrar(TASKID_INC, "inc");
    registrar.add_constraint(ProcessorConstraint(Processor::LOC_PROC));
    registrar.set_leaf();
    Runtime::preregister_task_variant<inc_field_task>(registrar, "inc");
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
