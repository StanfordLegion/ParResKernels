/*
Copyright (c) 2013, Intel Corporation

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

#ifndef PRK_LEGION_H
#define PRK_LEGION_H

#include "par-res-kern_general.h"

#include <cstdio>
#include <cassert>
#include <cmath>
#include <float.h>
#include "legion.h"
#include "default_mapper.h"
#include "par-res-kern_general.h"
using namespace Legion;
using namespace Legion::Mapping;

/* Report an error once and return from the top-level task */
#define ERROR_EXIT(...) \
  do { \
    LEGION_PRINT_ONCE(runtime, ctx, stderr, __VA_ARGS__); \
    Runtime::set_return_code(EXIT_FAILURE); \
    return; \
  } while(0)

/* Split n points into the given number of pieces as evenly as possible */
static inline Rect<1> split(int n, int pieces, int index)
{
  const int size = n / pieces;
  const int remainder = n % pieces;
  const int start = index * size + std::min(index, remainder);
  return Rect<1>(start, start + size + (index < remainder ? 1 : 0) - 1);
}

/* The kernels launch their tasks over (rank, thread) points. This functor
   runs all the points of a rank on that rank. */
class RankShardingFunctor : public ShardingFunctor
{
  public:
    static const ShardingID ID = 1;

    virtual ShardID shard(const DomainPoint& point,
                          const Domain& launchDomain,
                          const size_t totalShards)
    {
      return point[0] % totalShards;
    }
};

/* Mapper for tasks launched over (rank, thread) points */
class RankMapper : public DefaultMapper
{
  public:
    // The threads of a rank share one instance of the data they use. For each
    // partition by (rank, thread), rankPartitions has the color of the
    // partition by rank with the data to put in that instance.
    RankMapper(MapperRuntime *rt, Machine machine, Processor local,
               const char *mapperName,
               const std::map<Color, Color> &rankPartitions)
      : DefaultMapper(rt, machine, local, mapperName),
        rankPartitions(rankPartitions)
    {
    }

    using DefaultMapper::select_sharding_functor;
    virtual void select_sharding_functor(
                                const MapperContext               ctx,
                                const Task&                       task,
                                const SelectShardingFunctorInput& input,
                                SelectShardingFunctorOutput&      output)
    {
      if (task.is_index_space)
        output.chosen_functor = RankShardingFunctor::ID;
      else
        DefaultMapper::select_sharding_functor(ctx, task, input, output);
    }

    virtual void memoize_operation(const MapperContext  ctx,
                                   const Mappable&      mappable,
                                   const MemoizeInput&  input,
                                   MemoizeOutput&       output)
    {
      output.memoize = true;
    }

    virtual LogicalRegion default_policy_select_instance_region(
                                MapperContext ctx, Memory targetMemory,
                                const RegionRequirement &req,
                                const LayoutConstraintSet &constraints,
                                bool forceNewInstances,
                                bool meetsConstraints)
    {
      if (!runtime->has_parent_logical_partition(ctx, req.region))
        return req.region;
      const LogicalPartition threads =
        runtime->get_parent_logical_partition(ctx, req.region);
      const LogicalPartition ranks =
        runtime->get_logical_partition_by_color(ctx,
            runtime->get_parent_logical_region(ctx, threads),
            rankPartitions.at(
              runtime->get_logical_partition_color(ctx, threads)));
      const DomainPoint color =
        runtime->get_logical_region_color_point(ctx, req.region);
      return runtime->get_logical_subregion_by_color(ctx, ranks,
          DomainPoint(color[0]));
    }

  private:
    const std::map<Color, Color> rankPartitions;
};

#endif /* PRK_LEGION_H */
