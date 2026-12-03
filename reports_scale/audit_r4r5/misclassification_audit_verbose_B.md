# Stage 1 误杀审计（判读版）

判读口径：**这份文档应该被淘汰吗？**

- `ok` —— 淘汰正确（确实是垃圾 / 重复 / 含密钥 / 无有效代码）
- `fp` —— **误杀**（这份代码其实是有价值的训练数据）

填写方式：把每条下面的 `- 判定:` 改成 `- 判定: ok` 或 `- 判定: fp`（可选 `- 备注:`）。
全部填完后运行：

```bash
python -m src.scale.audit apply-verdicts <本文件> <对应的 .jsonl>
python -m src.scale.audit aggregate <对应的 .jsonl>
```

---

## B001 · cpp · R5 · dup_5gram_ratio

- doc_id: `cpp_00000_012929`
- repo_path: `test/reduce/merge_blocks_test.cpp`
- 触发详情: `dup_ratio=0.387`

```cpp
// Copyright (c) 2019 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "reduce_test_util.h"
#include "source/opt/build_module.h"
#include "source/reduce/merge_blocks_reduction_opportunity_finder.h"
#include "source/reduce/reduction_opportunity.h"

namespace spvtools {
namespace reduce {
namespace {

TEST(MergeBlocksReductionPassTest, BasicCheck) {
  std::string shader = R"(
               OpCapability Shader
          %1 = OpExtInstImport "GLSL.std.450"
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %4 "main"
               OpExecutionMode %4 OriginUpperLeft
               OpSource ESSL 310
               OpName %4 "main"
               OpName %8 "x"
          %2 = OpTypeVoid
          %3 = OpTypeFunction %2
          %6 = OpTypeInt 32 1
          %7 = OpTypePointer Function %6
          %9 = OpConstant %6 1
         %10 = OpConstant %6 2
         %11 = OpConstant %6 3
         %12 = OpConstant %6 4
          %4 = OpFunction %2 None %3
          %5 = OpLabel
          %8 = OpVariable %7 Function
               OpBranch %13
         %13 = OpLabel
               OpStore %8 %9
               OpBranch %14
         %14 = OpLabel
               OpStore %8 %10
               OpBranch %15
         %15 = OpLabel
               OpStore %8 %11
               OpBranch %16
         %16 = OpLabel
               OpStore %8 %12
               OpBranch %17
         %17 = OpLabel
               OpReturn
               OpFunctionEnd
... (仅显示前 60 行)
```

- 判定: fp
- 备注: SPIR-V reduce 测试，含完整 shader 用例，重复来自用例骨架

---

## B002 · cpp · R5 · dup_5gram_ratio

- doc_id: `cpp_00000_010204`
- repo_path: `selfdrive/can/dbc_out/gm_global_a_object.cc`
- 触发详情: `dup_ratio=0.518`

```cpp
#include <cstdint>

#include "common.h"

namespace {

const Signal sigs_161[] = {
    {
      .name = "TimeStatus",
      .b1 = 0,
      .b2 = 28,
      .bo = 36,
      .is_signed = false,
      .factor = 1,
      .offset = 0,
      .is_little_endian = false,
      .type = SignalType::DEFAULT,
    },
    {
      .name = "RollingCounter",
      .b1 = 28,
      .b2 = 2,
      .bo = 34,
      .is_signed = false,
      .factor = 1,
      .offset = 0,
      .is_little_endian = false,
      .type = SignalType::DEFAULT,
    },
};
const Signal sigs_309[] = {
    {
      .name = "CtLghtDet",
      .b1 = 7,
      .b2 = 1,
      .bo = 56,
      .is_signed = false,
      .factor = 1,
      .offset = 0,
      .is_little_endian = false,
      .type = SignalType::DEFAULT,
    },
    {
      .name = "HiBmRecmnd",
      .b1 = 6,
      .b2 = 1,
      .bo = 57,
      .is_signed = false,
      .factor = 1,
      .offset = 0,
      .is_little_endian = false,
      .type = SignalType::DEFAULT,
    },
};
const Signal sigs_774[] = {
    {
      .name = "RollingCounter",
      .b1 = 0,
      .b2 = 2,
      .bo = 62,
... (仅显示前 60 行)
```

- 判定: ok
- 备注: DBC 生成的信号表，模板高度重复

---

## B003 · javascript · R5 · dup_5gram_ratio

- doc_id: `javascript_00000_009271`
- repo_path: `src/pages/download.js`
- 触发详情: `dup_ratio=0.592`

```javascript
import React from 'react'

//import style from '../styles/download.module.scss'
import Layout from '../components/layout'
import '../styles/tooltips.css'
import Card from '../components/download/card'
import Feature from '../components/download/feature'
import styled from 'styled-components';

const Wrapper = styled.div`
  display: block;
  flex-direction: row;
  justify-content: space-around;
  padding: 20px 35px;
  margin: 0 auto;
  flex-wrap: wrap;
  @media (min-width: 850px) {
      display: flex;
      padding: 20px 0px;
      width: calc(100% - 9em);
  }
`

const DownloadPage = () => (
  <Layout>
    <Wrapper>
      <Card
      title="BandagedBD"
      download="https://github.com/rauenzi/BetterDiscordApp/releases">
        <Feature
        name="Themes"
        disabled="false"
        tooltip="false"
        tooltiptext={null}
        />
        <Feature
        name="Plugins"
        disabled="false"
        tooltip="false"
        tooltiptext={null}
        />
        <Feature
        name="CSS Hot-Reload"
        disabled="false"
        tooltip="false"
        tooltiptext={null}
        />
        <Feature
        name="Twitch.tv Emotes"
        disabled="false"
        tooltip="false"
        tooltiptext={null}
        />
        <Feature
        name="BetterTTV Emotes"
        disabled="false"
        tooltip="false"
        tooltiptext={null}
        />
        <Feature
... (仅显示前 60 行)
```

- 判定: ok
- 备注: Feature 属性块机械重复的 JSX

---

## B004 · cpp · R5 · dup_5gram_ratio

- doc_id: `cpp_00000_033114`
- repo_path: `src/test/fork_kore_from_blockinfo.cpp`
- 触发详情: `dup_ratio=0.511`

```cpp
// Copyright (c) 2011-2014 The Bitcoin Core developers
// Copyright (c) 2016 The KORE developers
// Distributed under the MIT/X11 software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include "chainparams.h"
#include "checkpoints.h"
#include "init.h"
#include "main.h" // pcoinsTip;
#include "tests_util.h"
#include "util.h"
#include "utiltime.h"

#include <boost/test/unit_test.hpp>


BOOST_AUTO_TEST_SUITE(fork_kore_from_blockinfo)

static const string strSecret("<KEY>");

//#define RUN_FORK_TESTS

#ifdef RUN_FORK_TESTS


BOOST_AUTO_TEST_CASE(quick_fork)
{
    
    // todo how to get this parameter from argument list ??
    //bool logToStdout = GetBoolArg("-logtostdout", false);
    bool logToStdout = true;
    SetMockTime(GetTime());
    
    if (fDebug) {
        LogPrintf("*************************************************** \n");
        LogPrintf("**  Starting fork_kore_from_blockinfo/quick_fork ** \n");
        LogPrintf("*************************************************** \n");
    }

    Checkpoints::fEnabled = false;
    int64_t oldTargetTimespan = Params().GetTargetTimespan();
    int64_t oldTargetSpacing = Params().GetTargetSpacing();
    int oldHeightToFork = Params().HeightToFork();

    int oldCoinBaseMaturity = Params().GetCoinMaturity();
    int oldStakeMinAge = Params().GetStakeMinAge();
    int oldModifier = Params().GetModifierInterval();
    // confirmations    : 3
    // remember that the miminum spacing is 10 !!!
    // spacing          : [confirmations-1, max(confirmations-1, value)]
    // modifierInterval : [spacing, spacing)]
    // pow blocks       : [confirmations + 1, max(confirmations+1, value)], this way we will have 2 modifiers
    int minConfirmations = 3;
    ModifiableParams()->setHeightToFork(9);
    ModifiableParams()->setTargetSpacing(minConfirmations - 1);
    ModifiableParams()->setStakeModifierInterval(minConfirmations - 1);
    ModifiableParams()->setCoinMaturity(minConfirmations); 
    ModifiableParams()->setStakeMinAge(0);
    ModifiableParams()->setTargetTimespan(1);
    ModifiableParams()->setEnableBigRewards(true);
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 真实 fork 单元测试，重复来自用例骨架

---

## B005 · javascript · R5 · dup_5gram_ratio

- doc_id: `javascript_00000_024383`
- repo_path: `src/example/wordplay.js`
- 触发详情: `dup_ratio=0.388`

```javascript
const config = {
  name: "不知道啊",  
  author: "haha",
  title: "WORDPLAY",
  subTitle: "This is a wordplay, this is subtltle.", 
  backgroundMusic: "https://m10.music.126.net/20190307143539/23e50e0e285eddd38d2f7d28e3b77744/ymusic/4831/e469/3558/d5e2bd7a328072eb01216a3ef07ac357.mp3",
  backgroundImage: "http://wx2.sinaimg.cn/mw690/0060lm7Tly1g0s2v40p8gj31c00u0ald.jpg",
  chapters: [
    {
      name: "Chapter 1",
      title: "Chapter 1",
      subTitle: "Do you know? This is Chapter 1.",
      backgroundMusic: "",
      backgroundImage: "http://wx2.sinaimg.cn/mw690/0060lm7Tly1g0u6ceu2mlj31400p0adl.jpg",
      duration: 2,
      transition: "",
      dialogues: [
        {
          name: "Dialogue 1",
          narration: "",
          caption: "This is Dialogue 1",
          duration: 0,
          actions: [
            {
              name: "Action 1",
              type: "next"
            }
          ]
        },
        {
          name: "Dialogue 2",
          narration: "",
          caption: "This is Dialogue 2",
          duration: 0,
          actions: [
            {
              name: "Action 2",
              type: "jump",
              next: "Dialogue 3"
            }
          ]
        },
        {
          name: "Dialogue 3",
          narration: "",
          caption: "This is Dialogue 3",
          duration: 0,
          actions: [
            {
              type: "end",
              name: "Action 3"
            }
          ]
        }
      ]
    },
    {
      name: "Chapter 2",
      title: "Chapter 2",
      subTitle: "Do you know? This is Chapter 2.",
... (仅显示前 60 行)
```

- 判定: ok
- 备注: 剧情配置数据，章节块重复

---

## B006 · cpp · R5 · dup_5gram_ratio

- doc_id: `cpp_00000_023403`
- repo_path: `src/solvers/lsearch_backtrack.cpp`
- 触发详情: `dup_ratio=0.378`

```cpp
#include "lsearch_backtrack.h"

using namespace nano;

lsearch_backtrack_armijo_t::lsearch_backtrack_armijo_t(const scalar_t c1, const scalar_t) :
        m_c1(c1)
{
}

lsearch_step_t lsearch_backtrack_armijo_t::get(const lsearch_step_t& step0, const scalar_t t0)
{
        auto t = t0;
        auto step = step0;

        for (int i = 0; i < m_max_iterations && t > lsearch_step_t::minimum() && t < lsearch_step_t::maximum(); ++ i)
        {
                if (!step.update(t))
                {
                        return step0;
                }
                else if (!step.has_armijo(m_c1))
                {
                        t *= m_decrement;
                }
                else
                {
                        step.update(t);
                        return step;
                }
        }

        return step0;
}

lsearch_backtrack_wolfe_t::lsearch_backtrack_wolfe_t(const scalar_t c1, const scalar_t c2) :
        m_c1(c1),
        m_c2(c2)
{
}

lsearch_step_t lsearch_backtrack_wolfe_t::get(const lsearch_step_t& step0, const scalar_t t0)
{
        auto t = t0;
        auto step = step0;

        for (int i = 0; i < m_max_iterations && t > lsearch_step_t::minimum() && t < lsearch_step_t::maximum(); ++ i)
        {
                if (!step.update(t))
                {
                        return step0;
                }
                else if (!step.has_armijo(m_c1))
                {
                        t *= m_decrement;
                }
                else if (!step.has_wolfe(m_c2))
                {
                        t *= m_increment;
                }
                else
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 两套线搜索实现，算法有实质差异

---

## B007 · cpp · R5 · dup_5gram_ratio

- doc_id: `cpp_00000_031269`
- repo_path: `com.ibm.streamsx.dps/impl/src/RedisClusterPlusPlusDBLayer.cpp`
- 触发详情: `dup_ratio=0.371`

```cpp
/*
# Licensed Materials - Property of IBM
# Copyright IBM Corp. 2011, 2020
# US Government Users Restricted Rights - Use, duplication or
# disclosure restricted by GSA ADP Schedule Contract with
# IBM Corp.
*/
/*
=====================================================================
Here is the copyright statement for our use of the hiredis APIs:

Hiredis was written by <NAME> (antirez at gmail) and
<NAME> (pcnoordhuis at gmail) and is released under the
BSD license.

Copyright (c) 2009-2011, <NAME> <antirez at gmail dot com>
Copyright (c) 2010-2011, <NAME> <pcnoordhuis at gmail dot com>

redis-plus-plus include files provide wrappers on top of the hiredis library.
This wrapper allows us to use the familiar hiredis APIs in the context of
a Redis cluster (Version 6 and higher) to provide HA facility for automatic
fail-over when a Redis instance or the entire machine crashes.
In addition, it provides the TLS/SSL support for the redis-cluster.
Please note that this redis-plus-plus wrapper supercedes the older 
hiredis-cluster wrapper that we also use in the DPS toolkit. If the Redis server
version is v5 and lower, one may continue to use the older hiredis-cluster in DPS.
If the Redis server version is v6 and higher, it is recommended to use the 
redis-cluster-plus-plus in order to work with both non-TLS and TLS.

The redis-plus-plus wrapper carries the Apache 2.0 copyright as shown in the following line.

A permissive license whose main conditions require preservation of copyright and license notices. 
Contributors provide an express grant of patent rights. Licensed works, modifications, and larger 
works may be distributed under different terms and without source code.
=====================================================================
*/

/*
==================================================================================================================
This CPP file contains the source code for the distributed process store (dps) back-end activities such as
insert, update, read, remove, etc. This dps implementation runs on top of the popular redis-cluster in-memory store.
Redis-Cluster is a simple, but a great open source effort that carries a BSD license.
Thanks to <NAME>, who created Redis, when he was 30 years old in 2009. What an amazing raw talent!!!
In a (2011) interview, he nicely describes about the reason to start that marvelous project.

http://www.thestartup.eu/2011/01/an-interview-with-salvatore-sanfilippo-creator-of-redis-cluster-working-out-of-sicily/

Redis-Cluster (Version 3 and higher) is a full fledged NoSQL data store with support for complex types such as list,
set, and hash. It also has APIs to perform store commands within a transaction block. Its replication, persistence,
and cluster features are far superior considering that its first release was done only in April/2015. 
As of Nov/2020, Redis is at version 6 with many more enhancements including TLS/SSL. To work with Redis v6 and higher
in cluster mode, DPS toolkit introduces a new redis-cluster-plus-plus option which is implemented in this file using
the popular redis-plus-plus C++ library. (DPS toolkit also supports two other options: "redis" for non-cluster
configuration and "redis-cluster" for cluster mode configuration for Redis v5 and lower versions.)

Any dpsXXXXX native function call made from a SPL composite will go through a serialization layer and then hit
this CPP file. Here, the purpose of such SPL native function calls will be fulfilled using the redis-plus-plus APIs.
After that, the results will be sent to a deserialization layer. From there, results will be transformed using the
correct SPL types and delivered back to the SPL composite. In general, our distributed process store provides
a "global + distributed" in-memory cache for different processes (multiple PEs from one or more Streams applications).
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 真实 redis cluster 封装实现

---

## B008 · python · R5 · dup_5gram_ratio

- doc_id: `python_00000_005286`
- repo_path: `heliosburn/django/hbproject/webui/models.py`
- 触发详情: `dup_ratio=0.351`

```python
import json
import re
from django.conf import settings
import requests
from webui.exceptions import BadRequestException, UnauthorizedException, ServerErrorException, RedirectException, \
    UnexpectedException, LocationHeaderNotFoundException, NotFoundException


def validate_response(response):
    if 200 <= response.status_code < 300:
        return True
    return False


def status_code_to_exception(status_code):
    if status_code == 400:
        return BadRequestException()
    if status_code == 401:
        return UnauthorizedException()
    if status_code == 404:
        return NotFoundException()
    if status_code >= 500:
        return ServerErrorException()
    if 300 <= status_code < 400:
        return RedirectException()
    return UnexpectedException()


def get_resource_id_or_raise_exception(resource_name, response):
    if not validate_response(response):
        exception = status_code_to_exception(response.status_code)
        exception.message = response.text
        raise exception
    location = response.headers.get('location')
    pattern = '.+{}\/(?P<id>\w+)'.format(resource_name)
    p = re.compile(pattern)
    m = p.match(location)
    try:
        resource_id = m.group('id')
        return resource_id
    except:
        return UnexpectedException('Could not get the resource ID from the response.')


class Base(object):
    def __init__(self, auth_token=None):
        self.auth_token = auth_token

    def get_url(self, extra=''):
        return '{base_url}{endpoint}{extra}'.format(base_url=settings.API_BASE_URL,
                                                    endpoint=object.__getattribute__(self, '__endpoint__'),
                                                    extra=extra)


class Session(Base):
    __endpoint__ = '/session/'
    __resourcename__ = 'session'

    def create(self, data):
        url = self.get_url()
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 真实 Django 模型与 API 客户端

---

## B009 · javascript · R5 · dup_5gram_ratio

- doc_id: `javascript_00000_004963`
- repo_path: `tests/integration/serializers/json-api-serializer/associations/collection-test.js`
- 触发详情: `dup_ratio=0.386`

```javascript
import Schema from 'ember-cli-mirage/orm/schema';
import Db from 'ember-cli-mirage/db';
import SerializerRegistry from 'ember-cli-mirage/serializer-registry';
import { Model, hasMany, belongsTo, JSONAPISerializer } from 'ember-cli-mirage';
import { module, test } from 'qunit';

module('Integration | Serializers | JSON API Serializer | Associations | Collection', {
  beforeEach() {
    this.schema = new Schema(new Db(), {
      wordSmith: Model.extend({
        posts: hasMany('blogPost', { inverse: 'author' })
      }),
      blogPost: Model.extend({
        author: belongsTo('wordSmith', { inverse: 'posts' }),
        comments: hasMany('fineComment', { inverse: 'post' })
      }),
      fineComment: Model.extend({
        post: belongsTo('blogPost')
      })
    });
  }
});

test(`it includes all relationships for a collection, regardless of being included`, function(assert) {
  let registry = new SerializerRegistry(this.schema, {
    application: JSONAPISerializer
  });
  this.schema.wordSmiths.create({ firstName: 'Link', age: 123 });
  this.schema.wordSmiths.create({ firstName: 'Zelda', age: 456 });

  let collection = this.schema.wordSmiths.all();
  let result = registry.serialize(collection);

  assert.deepEqual(result, {
    data: [{
      type: 'word-smiths',
      id: '1',
      attributes: {
        'first-name': 'Link',
        age: 123
      },
      relationships: {
        'posts': {
          data: []
        }
      }
    }, {
      type: 'word-smiths',
      id: '2',
      attributes: {
        'first-name': 'Zelda',
        age: 456
      },
      relationships: {
        'posts': {
          data: []
        }
      }
    }]
  });
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 真实序列化集成测试，重复来自用例结构

---

## B010 · python · R5 · dup_5gram_ratio

- doc_id: `python_00000_023263`
- repo_path: `dlkit/abstract_osid/calendaring/queries.py`
- 触发详情: `dup_ratio=0.354`

```python
"""Implementations of calendaring abstract base class queries."""
# pylint: disable=invalid-name
#     Method names comply with OSID specification.
# pylint: disable=no-init
#     Abstract classes do not define __init__.
# pylint: disable=too-few-public-methods
#     Some interfaces are specified as 'markers' and include no methods.
# pylint: disable=too-many-public-methods
#     Number of methods are defined in specification
# pylint: disable=too-many-ancestors
#     Inheritance defined in specification
# pylint: disable=too-many-arguments
#     Argument signature defined in specification.
# pylint: disable=duplicate-code
#     All apparent duplicates have been inspected. They aren't.
import abc


class EventQuery:
    """This is the query for searching events.

    Each method match request produces an ``AND`` term while multiple
    invocations of a method produces a nested ``OR``.

    """
    __metaclass__ = abc.ABCMeta

    @abc.abstractmethod
    def match_implicit(self, match):
        """Matches an event that is implicitly generated.

        :param match: ``true`` to match events implicitly generated, ``false`` to match events explicitly defined
        :type match: ``boolean``


        *compliance: mandatory -- This method must be implemented.*

        """
        pass

    @abc.abstractmethod
    def clear_implicit_terms(self):
        """Clears the implcit terms.



        *compliance: mandatory -- This method must be implemented.*

        """
        pass

    implicit_terms = property(fdel=clear_implicit_terms)

    @abc.abstractmethod
    def match_duration(self, low, high, match):
        """Matches the event duration between the given range inclusive.

        :param low: low duration range
        :type low: ``osid.calendaring.Duration``
        :param high: high duration range
... (仅显示前 60 行)
```

- 判定: ok
- 备注: 按 OSID 规范生成的抽象接口，纯样板

---

## B011 · cpp · R5 · dup_5gram_ratio

- doc_id: `cpp_00000_023117`
- repo_path: `src/tests/manual_tests/particle_system_solver3_tests.cpp`
- 触发详情: `dup_ratio=0.448`

```cpp
// Copyright (c) 2018 <NAME>
//
// I am making my contributions/submissions to this project solely in my
// personal capacity and am not conveying any rights to any intellectual
// property of any third parties.

#include <manual_tests.h>

#include <jet/rigid_body_collider3.h>
#include <jet/constant_vector_field3.h>
#include <jet/particle_system_solver3.h>
#include <jet/plane3.h>
#include <jet/point_particle_emitter3.h>

using namespace jet;

JET_TESTS(ParticleSystemSolver3);

JET_BEGIN_TEST_F(ParticleSystemSolver3, PerfectBounce) {
    Plane3Ptr plane = std::make_shared<Plane3>(Vector3D(0, 1, 0), Vector3D());
    RigidBodyCollider3Ptr collider
        = std::make_shared<RigidBodyCollider3>(plane);

    ParticleSystemSolver3 solver;
    solver.setCollider(collider);
    solver.setDragCoefficient(0.0);
    solver.setRestitutionCoefficient(1.0);

    ParticleSystemData3Ptr particles = solver.particleSystemData();
    particles->addParticle({0.0, 3.0, 0.0}, {1.0, 0.0, 0.0});

    Array1<double> x(1000);
    Array1<double> y(1000);
    char filename[256];
    snprintf(filename, sizeof(filename), "data.#line2,0000,x.npy");
    saveData(x.constAccessor(), 0, filename);
    snprintf(filename, sizeof(filename), "data.#line2,0000,y.npy");
    saveData(y.constAccessor(), 0, filename);

    Frame frame;
    frame.timeIntervalInSeconds = 1.0 / 300.0;
    for (; frame.index < 1000; frame.advance()) {
        solver.update(frame);

        x[frame.index] = particles->positions()[0].x;
        y[frame.index] = particles->positions()[0].y;
        snprintf(
            filename,
            sizeof(filename),
            "data.#line2,%04d,x.npy",
            frame.index);
        saveData(x.constAccessor(), frame.index, filename);
        snprintf(
            filename,
            sizeof(filename),
            "data.#line2,%04d,y.npy",
            frame.index);
        saveData(y.constAccessor(), frame.index, filename);
    }
}
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 粒子系统手动测试，真实物理用例

---

## B012 · javascript · R5 · dup_5gram_ratio

- doc_id: `javascript_00000_026173`
- repo_path: `src/api/models/explorePageModel.js`
- 触发详情: `dup_ratio=0.649`

```javascript
const postSchema = require('../schema/postSchema');
const pipeline = require('./pipeline');
const { page_size } = require('../utils/config');

exports.getAllPost = (page_no, userId, callback) => {
	try {
		postSchema
			.aggregate([
				{ $match: { active: 1.0 } },
				{
					$addFields: {
						postId: { $toString: '$_id' },
						userId: { $toObjectId: '$userId' },
					},
				},
				pipeline.postFilesLookup,
				pipeline.commentsLookup,
				pipeline.avgRatingLookup,
				pipeline.totalLikesLookup,
				pipeline.totalSaveLookup,
				pipeline.userLookup,
				{
					$lookup: {
						from: 'likes',
						let: { post_id: '$postId' },
						pipeline: [
							{
								$match: {
									$expr: { $eq: ['$postId', '$$post_id'] },
								},
							},
							{
								$match: {
									$expr: {
										$eq: ['$userId', String(userId)],
									},
								},
							},
							{
								$group: {
									_id: '$userId',
									files: { $push: '$postId' },
								},
							},
						],
						as: 'isLiked',
					},
				},
				{
					$lookup: {
						from: 'ratings',
						let: { post_id: '$postId' },
						pipeline: [
							{
								$match: {
									$expr: { $eq: ['$postId', '$$post_id'] },
								},
							},
							{
								$match: {
... (仅显示前 60 行)
```

- 判定: ok
- 备注: Mongo 聚合管道 $lookup 块高度重复

---

## B013 · python · R5 · dup_5gram_ratio

- doc_id: `python_00000_017147`
- repo_path: `video_level_models.py`
- 触发详情: `dup_ratio=0.383`

```python
# Copyright 2018 Deep Topology All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS-IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Contains model definitions."""
# noinspection PyUnresolvedReferences
import pathmagic
from tensorflow import flags
import attention_modules
import tensorflow as tf
import tensorflow.contrib.slim as slim
import models
import math

FLAGS = flags.FLAGS
flags.DEFINE_integer(
    "moe_num_mixtures", 2,
    "The number of mixtures (excluding the dummy 'expert') used for MoeModel.")


###############################################################################
# Baseline (Benchmark) models #################################################
###############################################################################
flags.DEFINE_float(
    "moe_l2", 1e-8,
    "L2 penalty for MoeModel.")
flags.DEFINE_integer(
    "moe_low_rank_gating", -1,
    "Low rank gating for MoeModel.")
flags.DEFINE_bool(
    "moe_prob_gating", False,
    "Prob gating for MoeModel.")
flags.DEFINE_string(
    "moe_prob_gating_input", "prob",
    "input Prob gating for MoeModel.")


class MoeModel(models.BaseModel):
    """A softmax over a mixture of logistic models (with L2 regularization)."""

    def create_model(self,
                     model_input,
                     vocab_size,
                     is_training,
                     num_mixtures=None,
                     l2_penalty=1e-8,
                     **unused_params):
        """Creates a Mixture of (Logistic) Experts model.
         It also includes the possibility of gating the probabilities
         The model consists of a per-class softmax distribution over a
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 多个 TF 模型定义，结构相似但各自独立

---

## B014 · cpp · R5 · dup_5gram_ratio

- doc_id: `cpp_00000_020275`
- repo_path: `selfdrive/can/dbc_out/cadillac_ct6_chassis.cc`
- 触发详情: `dup_ratio=0.353`

```cpp
#include <cstdint>

#include "common.h"

namespace {

const Signal sigs_338[] = {
    {
      .name = "LKASteeringCmd",
      .b1 = 2,
      .b2 = 14,
      .bo = 48,
      .is_signed = true,
      .factor = 1,
      .offset = 0,
      .is_little_endian = false,
      .type = SignalType::DEFAULT,
    },
    {
      .name = "LKASteeringCmdActive",
      .b1 = 0,
      .b2 = 1,
      .bo = 63,
      .is_signed = false,
      .factor = 1,
      .offset = 0,
      .is_little_endian = false,
      .type = SignalType::DEFAULT,
    },
    {
      .name = "LKASVehicleSpeed",
      .b1 = 19,
      .b2 = 13,
      .bo = 32,
      .is_signed = false,
      .factor = 0.22,
      .offset = 0,
      .is_little_endian = false,
      .type = SignalType::DEFAULT,
    },
    {
      .name = "SetMe1",
      .b1 = 18,
      .b2 = 1,
      .bo = 45,
      .is_signed = false,
      .factor = 1,
      .offset = 0,
      .is_little_endian = false,
      .type = SignalType::DEFAULT,
    },
    {
      .name = "RollingCounter",
      .b1 = 16,
      .b2 = 2,
      .bo = 46,
      .is_signed = false,
      .factor = 1,
      .offset = 0,
      .is_little_endian = false,
... (仅显示前 60 行)
```

- 判定: ok
- 备注: DBC 生成的信号表

---

## B015 · cpp · R5 · dup_5gram_ratio

- doc_id: `cpp_00000_015202`
- repo_path: `test/helpers/vector_element.cc`
- 触发详情: `dup_ratio=0.354`

```cpp
/*
 * Copyright 2018 Codeplay Software Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <gtest/gtest.h>

#include "src/helpers/vector_element.h"

#include <CL/sycl.hpp>

template <typename T>
struct VectorElementTest : public ::testing::Test {};

using NumericTypes = ::testing::Types<float, double>;
TYPED_TEST_CASE(VectorElementTest, NumericTypes);

TYPED_TEST(VectorElementTest, NonVectorTypes) {
  TypeParam a = 0;
  TypeParam val = sycldnn::helpers::vector_element::get(a, 0);
  EXPECT_EQ(a, val);

  TypeParam const b = 10;
  sycldnn::helpers::vector_element::set(a, 0, b);
  EXPECT_EQ(b, a);
}
TYPED_TEST(VectorElementTest, Vector1DType) {
  using Vec = cl::sycl::vec<TypeParam, 1>;
  TypeParam a = 0;
  Vec vec{a};
  TypeParam val = sycldnn::helpers::vector_element::get(vec, 0);
  EXPECT_EQ(a, val);

  TypeParam const b = 10;
  sycldnn::helpers::vector_element::set(vec, 0, b);
  EXPECT_EQ(b, vec.s0());
}
TYPED_TEST(VectorElementTest, Vector2DType) {
  using Vec = cl::sycl::vec<TypeParam, 2>;
  TypeParam a0 = 0;
  TypeParam a1 = 1;
  Vec vec{a0, a1};
  TypeParam val_0 = sycldnn::helpers::vector_element::get(vec, 0);
  EXPECT_EQ(a0, val_0);

  TypeParam val_1 = sycldnn::helpers::vector_element::get(vec, 1);
  EXPECT_EQ(a1, val_1);

  TypeParam const b0 = 10;
  sycldnn::helpers::vector_element::set(vec, 0, b0);
... (仅显示前 60 行)
```

- 判定: ok
- 备注: typed test 各维度机械复制

---

## B016 · javascript · R5 · dup_5gram_ratio

- doc_id: `javascript_00000_029902`
- repo_path: `src/api/gist/index.js`
- 触发详情: `dup_ratio=0.397`

```javascript
import axios from "axios";
import { ORDER_KEY } from "constants";
import { TIER_LIST_KEY } from "constants";
import { makeFileNameFromTitle } from "helpers";

const personalAccessToken = `ghp_${process.env.REACT_APP_PAT}`;
const gists = JSON.parse(process.env.REACT_APP_GIST);
const apiLink = 'https://api.github.com/gists';

const getAll = async (type) => {
    try {
        const gist = gists[type];
        const { data } = await axios.get(`${apiLink}/${gist}`);
        return data.files;
    } catch(e) {
        console.log(e);
    }
};

const addNewFile = async (type, contentJson) => {
    const filename = makeFileNameFromTitle(contentJson['Title']);
    try {
        const gist = gists[type];
        const { data } = (await axios.post(`${apiLink}/${gist}`, 
        {
            files: {
                [filename]: {
                    content: JSON.stringify(contentJson),
                },
            }
        },
        { headers: { Authorization: `Bearer ${personalAccessToken}` } }));
        return data.files;
    } catch(e) {
        console.log(e);
    }
};

const updateExistingFile = async (title, type, data, newData) => {
    const filename = makeFileNameFromTitle(title);
    if(!data[filename]) return;
    const newContent = {
        ...data[filename],
        ...newData
    };
    try {
        const gist = gists[type];
        const { data } = (await axios.post(`${apiLink}/${gist}`, 
        {
            files: {
                [filename]: {
                    content: JSON.stringify(newContent),
                },
            }
        },
        { headers: { Authorization: `Bearer ${personalAccessToken}` } }));
        return data.files;
    } catch(e) {
        console.log(e);
    }
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 真实 GitHub Gist API 封装

---

## B017 · python · R5 · dup_5gram_ratio

- doc_id: `python_00000_023408`
- repo_path: `tests/test_generate_unique_id_function.py`
- 触发详情: `dup_ratio=0.697`

```python
import warnings
from typing import List

from fastapi import APIRouter, FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from pydantic import BaseModel


def custom_generate_unique_id(route: APIRoute):
    return f"foo_{route.name}"


def custom_generate_unique_id2(route: APIRoute):
    return f"bar_{route.name}"


def custom_generate_unique_id3(route: APIRoute):
    return f"baz_{route.name}"


class Item(BaseModel):
    name: str
    price: float


class Message(BaseModel):
    title: str
    description: str


def test_top_level_generate_unique_id():
    app = FastAPI(generate_unique_id_function=custom_generate_unique_id)
    router = APIRouter()

    @app.post("/", response_model=List[Item], responses={404: {"model": List[Message]}})
    def post_root(item1: Item, item2: Item):
        return item1, item2  # pragma: nocover

    @router.post(
        "/router", response_model=List[Item], responses={404: {"model": List[Message]}}
    )
    def post_router(item1: Item, item2: Item):
        return item1, item2  # pragma: nocover

    app.include_router(router)
    client = TestClient(app)
    response = client.get("/openapi.json")
    data = response.json()
    assert data == {
        "openapi": "3.0.2",
        "info": {"title": "FastAPI", "version": "0.1.0"},
        "paths": {
            "/": {
                "post": {
                    "summary": "Post Root",
                    "operationId": "foo_post_root",
                    "requestBody": {
                        "content": {
                            "application/json": {
... (仅显示前 60 行)
```

- 判定: ok
- 备注: 三份几乎相同的 openapi 期望断言

---

## B018 · python · R5 · dup_5gram_ratio

- doc_id: `python_00000_018508`
- repo_path: `test/unit/test_utils.py`
- 触发详情: `dup_ratio=0.367`

```python
import unittest

import dbt.utils


class TestDeepMerge(unittest.TestCase):

    def test__simple_cases(self):
        cases = [
            {'args': [{}, {'a': 1}],
             'expected': {'a': 1},
             'description': 'one key into empty'},
            {'args': [{}, {'b': 1}, {'a': 1}],
             'expected': {'a': 1, 'b': 1},
             'description': 'three merges'},
        ]

        for case in cases:
            actual = dbt.utils.deep_merge(*case['args'])
            self.assertEquals(
                case['expected'], actual,
                'failed on {} (actual {}, expected {})'.format(
                    case['description'], actual, case['expected']))


class TestMerge(unittest.TestCase):

    def test__simple_cases(self):
        cases = [
            {'args': [{}, {'a': 1}],
             'expected': {'a': 1},
             'description': 'one key into empty'},
            {'args': [{}, {'b': 1}, {'a': 1}],
             'expected': {'a': 1, 'b': 1},
             'description': 'three merges'},
        ]

        for case in cases:
            actual = dbt.utils.deep_merge(*case['args'])
            self.assertEquals(
                case['expected'], actual,
                'failed on {} (actual {}, expected {})'.format(
                    case['description'], actual, case['expected']))
```

- 判定: ok
- 备注: 两个测试类主体完全复制粘贴

---

## B019 · javascript · R5 · dup_5gram_ratio

- doc_id: `javascript_00000_014989`
- repo_path: `tradebook-vite/src/store/modules/funds/state.js`
- 触发详情: `dup_ratio=0.807`

```javascript
export default () => ({
  wallets: [
    {
      wallet_name: "<NAME>",
      wallet_description: "wallet for crypto",
      wallet_id: 0,
      wallet_created_on: "15-6-21",
      wallet_expiry: "15-12-21",
      wallet_balance: 2000,
      wallet_epochs: 1,
      wallet_history: [
        {
          tx_id: 0,
          tx_mode: "deposit",
          tx_amount: "3000",
          tx_date: "15-7-21",
          tx_resolved_balance: "3000",
        },
        {
          tx_id: 1,
          tx_mode: "withdraw",
          tx_amount: "1000",
          tx_date: "15-7-21",
          tx_resolved_balance: "2000",
        },
      ],
    },
    {
      wallet_name: "<NAME>",
      wallet_description: "wallet for crypto",
      wallet_id: 0,
      wallet_created_on: "15-6-21",
      wallet_expiry: "15-12-21",
      wallet_balance: 2000,
      wallet_epochs: 1,
      wallet_history: [
        {
          tx_id: 0,
          tx_mode: "deposit",
          tx_amount: "3000",
          tx_date: "15-7-21",
          tx_resolved_balance: "3000",
        },
        {
          tx_id: 1,
          tx_mode: "withdraw",
          tx_amount: "1000",
          tx_date: "15-7-21",
          tx_resolved_balance: "2000",
        },
      ],
    },
    {
      wallet_name: "<NAME>",
      wallet_description: "wallet for crypto",
      wallet_id: 0,
      wallet_created_on: "15-6-21",
      wallet_expiry: "15-12-21",
      wallet_balance: 2000,
      wallet_epochs: 1,
... (仅显示前 60 行)
```

- 判定: ok
- 备注: 钱包 fixture 完全重复（0.807）

---

## B020 · javascript · R5 · dup_5gram_ratio

- doc_id: `javascript_00000_022379`
- repo_path: `code/admin/js/dashboard.js`
- 触发详情: `dup_ratio=0.429`

```javascript
(function($) {
  'use strict';
  $(function() {
    if ($("#sales-chart").length) {
      var areaData = {
        labels: ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug","Sep", "Oct"],
        datasets: [{
            data: [180, 125, 275, 30, 110, 110, 110, 170, 110, 160],
            backgroundColor: [
              'rgba(179, 180, 232, 0.78)'
            ],
            borderColor: [
              '#304894'
            ],
            borderWidth: 1,
            fill: 'origin',
            label: "purchases"
          },
          {
            data: [50, 220,125, 60, 180, 90, 285, 65, 100, 200],
            backgroundColor: [
              '#d1e6fa'
            ],
            borderColor: [
              '#6fd1f6'
            ],
            borderWidth: 1,
            fill: 'origin',
            label: "services"
          }
        ]
      };
      var areaOptions = {
        responsive: true,
        maintainAspectRatio: true,
        plugins: {
          filler: {
            propagate: false
          }
        },
        scales: {
          xAxes: [{
            display: false,
            ticks: {
              display: true
            },
            gridLines: {
              display: false,
              drawBorder: false,
              color: 'transparent',
              zeroLineColor: '#eeeeee'
            }
          }],
          yAxes: [{
            display: false,
            ticks: {
              display: true,
              autoSkip: false,
              maxRotation: 0,
              stepSize: 100,
... (仅显示前 60 行)
```

- 判定: ok
- 备注: 图表配置块重复

---

## B021 · python · R5 · dup_5gram_ratio

- doc_id: `python_00000_009702`
- repo_path: `octavia_tempest_plugin/services/load_balancer/v2/listener_client.py`
- 触发详情: `dup_ratio=0.493`

```python
#   Copyright 2017 GoDaddy
#
#   Licensed under the Apache License, Version 2.0 (the "License"); you may
#   not use this file except in compliance with the License. You may obtain
#   a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
#   WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
#   License for the specific language governing permissions and limitations
#   under the License.
#

from oslo_serialization import jsonutils

from tempest import config

from octavia_tempest_plugin.services.load_balancer.v2 import base_client

CONF = config.CONF
Unset = base_client.Unset


class ListenerClient(base_client.BaseLBaaSClient):

    root_tag = 'listener'
    list_root_tag = 'listeners'

    def create_listener(self, protocol, protocol_port, loadbalancer_id,
                        name=Unset, description=Unset, admin_state_up=Unset,
                        connection_limit=Unset, timeout_client_data=Unset,
                        timeout_member_connect=Unset,
                        timeout_member_data=Unset, timeout_tcp_inspect=Unset,
                        insert_headers=Unset, default_pool_id=Unset,
                        default_tls_container_ref=Unset,
                        sni_container_refs=Unset, client_authentication=Unset,
                        client_ca_tls_container_ref=Unset,
                        client_crl_container_ref=Unset,
                        return_object_only=True):
        """Create a listener.

        :param protocol: The protocol for the resource.
        :param protocol_port: The protocol port number for the resource.
        :param loadbalancer_id: The ID of the load balancer.
        :param name: Human-readable name of the resource.
        :param description: A human-readable description for the resource.
        :param admin_state_up: The administrative state of the resource, which
                               is up (true) or down (false).
        :param connection_limit: The maximum number of connections permitted
                                 for this listener. Default value is -1 which
                                 represents infinite connections.
        :param timeout_client_data: Frontend client inactivity timeout in
                                    milliseconds.
        :param timeout_member_connect: Backend member connection timeout in
                                       milliseconds.
        :param timeout_member_data: Backend member inactivity timeout in
                                    milliseconds.
        :param timeout_tcp_inspect: Time, in milliseconds, to wait for
... (仅显示前 60 行)
```

- 判定: ok
- 备注: 样板化 API 封装，参数与文档重复

---

## B022 · javascript · R5 · dup_5gram_ratio

- doc_id: `javascript_00000_028846`
- repo_path: `code/src/graphql/mutations.js`
- 触发详情: `dup_ratio=0.421`

```javascript
/* eslint-disable */
// this is an auto generated file. This will be overwritten

export const createPhoto = /* GraphQL */ `
  mutation CreatePhoto(
    $input: CreatePhotoInput!
    $condition: ModelPhotoConditionInput
  ) {
    createPhoto(input: $input, condition: $condition) {
      id
      name
      description
      fullsize {
        region
        bucket
        key
      }
      thumbnail {
        region
        bucket
        key
      }
      contentType
      createdAt
      updatedAt
      owner
    }
  }
`;
export const deletePhoto = /* GraphQL */ `
  mutation DeletePhoto(
    $input: DeletePhotoInput!
    $condition: ModelPhotoConditionInput
  ) {
    deletePhoto(input: $input, condition: $condition) {
      id
      name
      description
      fullsize {
        region
        bucket
        key
      }
      thumbnail {
        region
        bucket
        key
      }
      contentType
      createdAt
      updatedAt
      owner
    }
  }
`;
export const updatePhoto = /* GraphQL */ `
  mutation UpdatePhoto(
    $input: UpdatePhotoInput!
    $condition: ModelPhotoConditionInput
  ) {
... (仅显示前 60 行)
```

- 判定: ok
- 备注: auto generated GraphQL 文件

---

## B023 · javascript · R5 · dup_5gram_ratio

- doc_id: `javascript_00000_030570`
- repo_path: `forms-flow-web/src/_tests_/test-components/test-form/constants.js`
- 触发详情: `dup_ratio=0.451`

```javascript
/* istanbul ignore file */
export const mockstate = {
    "user": {
        "roles": [
            "formsflow-client",
            "formsflow-reviewer",
            "formsflow-designer"
        ],
        "userDetail": {
            "email_verified": false,
            "role": [
                "formsflow-client",
                "formsflow-reviewer",
                "formsflow-designer"
            ],
            "name": "<NAME>",
            "preferred_username": "sample name",
            "given_name": "name 1",
            "family_name": "name2"
        },
        "isAuthenticated": true,
        "currentPage": "",
        "showApplications": true,
        "showViewSubmissions": true
    },
  
    "formDelete": {
        "formSubMissionDelete": {
            "modalOpen": false,
            "submissionId": "",
            "formId": ""
        },
        "formDelete": {
            "modalOpen": false,
            "formId": "",
            "formName": ""
        },
        "formSubmissionError": {
            "modalOpen": false,
            "message": ""
        },
        "isFormSubmissionLoading": false,
        "isFormWorkflowSaved": false
    },
    "bpmForms": {
        "error": "",
        "formsFullList": [],
        "forms": [],
        "isActive": false,
        "limit": 10,
        "pagination": {
            "numPages": 0,
            "page": 1,
            "total": 0
        },
        "query": {},
        "select": "",
        "sort": "",
        "totalForms": "",
        "maintainPagination": false
... (仅显示前 60 行)
```

- 判定: ok
- 备注: 前端 mock state 夹具数据

---

## B024 · python · R5 · dup_5gram_ratio

- doc_id: `python_00000_022007`
- repo_path: `ivy/container/gradients.py`
- 触发详情: `dup_ratio=0.360`

```python
from typing import Optional, Union, List, Dict

# local
import ivy
from ivy.container.base import ContainerBase


# noinspection PyMissingConstructor
class ContainerWithGradients(ContainerBase):
    @staticmethod
    def static_optimizer_update(
        w,
        effective_grad,
        lr,
        inplace=None,
        stop_gradients=True,
        key_chains: Optional[Union[List[str], Dict[str, str]]] = None,
        to_apply: bool = True,
        prune_unapplied: bool = False,
        map_sequences: bool = False,
    ) -> ivy.Container:

        return ContainerBase.multi_map_in_static_method(
            "optimizer_update",
            w,
            effective_grad,
            lr,
            inplace=inplace,
            stop_gradients=stop_gradients,
            key_chains=key_chains,
            to_apply=to_apply,
            prune_unapplied=prune_unapplied,
            map_sequences=map_sequences,
        )

    def optimizer_update(
        self: ivy.Container,
        effective_grad,
        lr,
        inplace=None,
        stop_gradients=True,
        key_chains: Optional[Union[List[str], Dict[str, str]]] = None,
        to_apply: bool = True,
        prune_unapplied: bool = False,
        map_sequences: bool = False,
    ) -> ivy.Container:
        return self.static_optimizer_update(
            self,
            effective_grad,
            lr,
            inplace,
            stop_gradients,
            key_chains,
            to_apply,
            prune_unapplied,
            map_sequences,
        )

    @staticmethod
    def static_gradient_descent_update(
... (仅显示前 60 行)
```

- 判定: ok
- 备注: 模板化 static/instance 包装方法

---

## B025 · javascript · R5 · dup_5gram_ratio

- doc_id: `javascript_00000_020974`
- repo_path: `lib/requestHandler.js`
- 触发详情: `dup_ratio=0.385`

```javascript
const request = require("request");

module.exports = RequestHandler;

function RequestHandler(credential){
    this.key            = credential.key;
    this.url            = "https://api.scalapay.io";
    this.version        = "v1";

    /* Access Token */
    this.accessToken    = 0;
    this.keyExpire      = 0;
    this.keyCreated     = Math.floor(Date.now()/1000);

    /* Errors */
    this.error = [
        "Not logged in" //Not logged in
    ];
}

/**
 * Test if the user is logged in
 */
RequestHandler.prototype.isAuth = function isAuth() {
    if(this.accessToken == 0 || (this.keyCreated + this.keyExpire < Math.floor(Date.now()/1000))){
        return false;
    }
    return true;
}

/**
 * Test if the user is logged in
 */
RequestHandler.prototype.test = function test(callback) {
    if(!this.isAuth()){
        return callback(this.error[0]);
    }
}

/**
 * Login User
 */
RequestHandler.prototype.login = function login(email, password, callback) {
    var options = {
        url: this.url + '/' + this.version + '/login',
        headers: {
            'Content-Type':'application/json'
        },
        method: 'POST',
        form: {
            email: email,
            password: password,
            key: this.key
        }
    };

    request(options, (error, response, body) => {
        if(error){
            console.log("Error: " + error);
            return callback(error);
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 真实支付 API 客户端

---

## B026 · javascript · R5 · dup_5gram_ratio

- doc_id: `javascript_00000_017200`
- repo_path: `GSI/gsi.js`
- 触发详情: `dup_ratio=0.435`

```javascript
{
  data= [
   {
   name:'chloral',
   CAS:75876,
   type:'O',
      m_mol	: ' 147.38834	',
   S	: ' 8300000	',
   p_vap	: ' 35	',
   H	: ' 2.66048e-005	',
   Koc	: ' 0.80248385672	',
   Kow	: ' 1.1897	',
   D_air	: ' 0.0385	',
   D_w	: ' 9.7e-006	',
   BA	: ' 1	',
   LoD_w	:NaN,
   LoD_s	:NaN,
   lambda_s	:NaN,
   lambda_u	:NaN,
   theta_ag	:NaN,
   theta_bg	:NaN,
   EPA_w	: ' C	',
   is_carc	: ' FALSE	',
   SF_o	:NaN,
   UR_inhal	:NaN,
   Ref_oral	: ' 0.1	',
   Ref_inh	: ' 0.005	',
   ads_derm	: ' 0	',
   ads_gast	: ' 0.8	',
   derm_per	:NaN,
   derm_lag	:NaN,
   derm_exp	:NaN,
   derm_contr	:NaN,
   MCL_1	:NaN,
   MCL_2	:NaN,
   PEL_TWA	:NaN,
   AqLP_w	:NaN,
   AqLP_bio	:NaN,
   HH_w_drink	:NaN,
   HH_fish	:NaN,
   HH_fish_sa	:NaN,
   },
   {
   name:'chloral-hydrate-1-1-ethanediol-2-2-2-trichloro',
   CAS:302170,
   type:'O',
      m_mol	: ' 165.4026	',
   S	: ' 1801817	',
   p_vap	: ' 0.000979	',
   H	: ' 4.913574e-009	',
   Koc	: ' 0.7272904	',
   Kow	: ' 0.32957	',
   D_air	: ' 0.074347	',
   D_w	: ' 9.1631230055e-006	',
   BA	: ' 1	',
   LoD_w	:NaN,
   LoD_s	:NaN,
   lambda_s	:NaN,
   lambda_u	:NaN,
   theta_ag	:NaN,
... (仅显示前 60 行)
```

- 判定: ok
- 备注: 化学品参数数据表，非代码

---

## B027 · cpp · R5 · dup_5gram_ratio

- doc_id: `cpp_00000_034279`
- repo_path: `VTK/Graphics/vtkSubPixelPositionEdgels.cxx`
- 触发详情: `dup_ratio=0.395`

```cpp
/*=========================================================================

  Program:   Visualization Toolkit
  Module:    $RCSfile$

  Copyright (c) <NAME>, <NAME>, <NAME>
  All rights reserved.
  See Copyright.txt or http://www.kitware.com/Copyright.htm for details.

     This software is distributed WITHOUT ANY WARRANTY; without even
     the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR
     PURPOSE.  See the above copyright notice for more information.

=========================================================================*/
#include "vtkSubPixelPositionEdgels.h"

#include "vtkDoubleArray.h"
#include "vtkFloatArray.h"
#include "vtkMath.h"
#include "vtkInformation.h"
#include "vtkInformationVector.h"
#include "vtkObjectFactory.h"
#include "vtkPointData.h"
#include "vtkPolyData.h"
#include "vtkStreamingDemandDrivenPipeline.h"
#include "vtkStructuredPoints.h"

vtkCxxRevisionMacro(vtkSubPixelPositionEdgels, "$Revision$");
vtkStandardNewMacro(vtkSubPixelPositionEdgels);

vtkSubPixelPositionEdgels::vtkSubPixelPositionEdgels()
{
  this->TargetFlag = 0;
  this->TargetValue = 0.0;

  this->SetNumberOfInputPorts(2);
}

vtkSubPixelPositionEdgels::~vtkSubPixelPositionEdgels()
{
}

int vtkSubPixelPositionEdgels::RequestData(
  vtkInformation *vtkNotUsed(request),
  vtkInformationVector **inputVector,
  vtkInformationVector *outputVector)
{
  // get the info objects
  vtkInformation *inInfo = inputVector[0]->GetInformationObject(0);
  vtkInformation *gradMapsInfo = inputVector[1]->GetInformationObject(0);
  vtkInformation *outInfo = outputVector->GetInformationObject(0);

  // get the input and output
  vtkPolyData *input = vtkPolyData::SafeDownCast(
    inInfo->Get(vtkDataObject::DATA_OBJECT()));
  vtkStructuredPoints *gradMaps = vtkStructuredPoints::SafeDownCast(
    gradMapsInfo->Get(vtkDataObject::DATA_OBJECT()));
  vtkPolyData *output = vtkPolyData::SafeDownCast(
    outInfo->Get(vtkDataObject::DATA_OBJECT()));
  
... (仅显示前 60 行)
```

- 判定: fp
- 备注: VTK 真实算法实现

---

## B028 · cpp · R5 · dup_5gram_ratio

- doc_id: `cpp_00000_032374`
- repo_path: `plugins/WinVST/VinylDither/VinylDitherProc.cpp`
- 触发详情: `dup_ratio=0.426`

```cpp
/* ========================================
 *  VinylDither - VinylDither.h
 *  Copyright (c) 2016 airwindows, All rights reserved
 * ======================================== */

#ifndef __VinylDither_H
#include "VinylDither.h"
#endif

void VinylDither::processReplacing(float **inputs, float **outputs, VstInt32 sampleFrames) 
{
    float* in1  =  inputs[0];
    float* in2  =  inputs[1];
    float* out1 = outputs[0];
    float* out2 = outputs[1];

	double absSample;

	int processing = (VstInt32)( A * 1.999 );
	bool highres = false;
	if (processing == 1) highres = true;
	float scaleFactor;
	if (highres) scaleFactor = 8388608.0;
	else scaleFactor = 32768.0;
	float derez = B;
	if (derez > 0.0) scaleFactor *= pow(1.0-derez,6);
	if (scaleFactor < 0.0001) scaleFactor = 0.0001;
	float outScale = scaleFactor;
	if (outScale < 8.0) outScale = 8.0;
    
    while (--sampleFrames >= 0)
    {
		long double inputSampleL = *in1;
		long double inputSampleR = *in2;
		if (fabs(inputSampleL)<1.18e-37) inputSampleL = fpd * 1.18e-37;
		fpd ^= fpd << 13; fpd ^= fpd >> 17; fpd ^= fpd << 5;
		if (fabs(inputSampleR)<1.18e-37) inputSampleR = fpd * 1.18e-37;
		fpd ^= fpd << 13; fpd ^= fpd >> 17; fpd ^= fpd << 5;

		inputSampleL *= scaleFactor;
		inputSampleR *= scaleFactor;
		//0-1 is now one bit, now we dither
		
		absSample = ((rand()/(double)RAND_MAX) - 0.5);
		nsL[0] += absSample; nsL[0] /= 2; absSample -= nsL[0];
		absSample += ((rand()/(double)RAND_MAX) - 0.5);
		nsL[1] += absSample; nsL[1] /= 2; absSample -= nsL[1];
		absSample += ((rand()/(double)RAND_MAX) - 0.5);
		nsL[2] += absSample; nsL[2] /= 2; absSample -= nsL[2];
		absSample += ((rand()/(double)RAND_MAX) - 0.5);
		nsL[3] += absSample; nsL[3] /= 2; absSample -= nsL[3];
		absSample += ((rand()/(double)RAND_MAX) - 0.5);
		nsL[4] += absSample; nsL[4] /= 2; absSample -= nsL[4];
		absSample += ((rand()/(double)RAND_MAX) - 0.5);
		nsL[5] += absSample; nsL[5] /= 2; absSample -= nsL[5];
		absSample += ((rand()/(double)RAND_MAX) - 0.5);
		nsL[6] += absSample; nsL[6] /= 2; absSample -= nsL[6];
		absSample += ((rand()/(double)RAND_MAX) - 0.5);
		nsL[7] += absSample; nsL[7] /= 2; absSample -= nsL[7];
		absSample += ((rand()/(double)RAND_MAX) - 0.5);
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 音频 dither DSP，重复来自循环展开

---

## B029 · python · R5 · dup_5gram_ratio

- doc_id: `python_00000_000284`
- repo_path: `readgadget/modules/rs_structs.py`
- 触发详情: `dup_ratio=0.421`

```python
import numpy as np
import sys

## ROCKSTAR ##
halostruct1 = np.dtype([('id',np.int64),
                        ('pos',np.float32,(6,)),
                        ('corevel',np.float32,(3,)),
                        ('bulkvel',np.float32,(3,)),
                        ('m',np.float32),
                        ('r',np.float32),
                        ('child_r',np.float32),
                        ('vmax_r',np.float32),
                        ('mgrav',np.float32),
                        ('vmax',np.float32),
                        ('rvmax',np.float32),
                        ('rs',np.float32),
                        ('klypin_rs',np.float32),
                        ('vrms',np.float32),
                        ('J',np.float32,(3,)),
                        ('energy',np.float32),
                        ('spin',np.float32),
                        ('alt_m',np.float32,(4,)),
                        ('Xoff',np.float32),
                        ('Voff',np.float32),
                        ('b_to_a',np.float32),
                        ('c_to_a',np.float32),
                        ('A',np.float32,(3,)),
                        ('b_to_a2',np.float32),
                        ('c_to_a2',np.float32),
                        ('A2',np.float32,(3,)),
                        ('bullock_spin',np.float32),
                        ('kin_to_pot',np.float32),
                        ('m_pe_b',np.float32),
                        ('m_pe_d',np.float32),
                        ('dummy1',np.float32),              ## ALIGNMENT
                        ('num_p',np.int64),
                        ('num_child_particles',np.int64),
                        ('p_start',np.int64),
                        ('desc',np.int64),
                        ('flags',np.int64),
                        ('n_core',np.int64),
                        ('dummy2',np.float32),              ## ALIGNMENT
                        ('min_pos_err',np.float32),
                        ('min_vel_err',np.float32),
                        ('min_bulkvel_err',np.float32)
                    ])

halostruct2 = np.dtype([('id',np.int64),
                        ('pos',np.float32,(6,)),
                        ('corevel',np.float32,(3,)),
                        ('bulkvel',np.float32,(3,)),
                        ('m',np.float32),
                        ('r',np.float32),
                        ('child_r',np.float32),
                        ('vmax_r',np.float32),
                        ('mgrav',np.float32),
                        ('vmax',np.float32),
                        ('rvmax',np.float32),
                        ('rs',np.float32),
                        ('klypin_rs',np.float32),
... (仅显示前 60 行)
```

- 判定: ok
- 备注: dtype 定义重复度高

---

## B030 · cpp · R5 · dup_5gram_ratio

- doc_id: `cpp_00000_006183`
- repo_path: `src/graphics/tests/goldfish_test/goldfish_test.cc`
- 触发详情: `dup_ratio=0.377`

```cpp
// Copyright 2019 The Fuchsia Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#include <fcntl.h>
#include <fuchsia/hardware/goldfish/llcpp/fidl.h>
#include <fuchsia/sysmem/llcpp/fidl.h>
#include <lib/fdio/directory.h>
#include <lib/fdio/fdio.h>
#include <lib/zx/channel.h>
#include <lib/zx/time.h>
#include <lib/zx/vmar.h>
#include <lib/zx/vmo.h>
#include <unistd.h>
#include <zircon/syscalls.h>
#include <zircon/types.h>

#include <gtest/gtest.h>

TEST(GoldfishPipeTests, GoldfishPipeTest) {
  int fd = open("/dev/class/goldfish-pipe/000", O_RDWR);
  EXPECT_GE(fd, 0);

  zx::channel channel;
  EXPECT_EQ(fdio_get_service_handle(fd, channel.reset_and_get_address()), ZX_OK);

  zx::channel pipe_client;
  zx::channel pipe_server;
  EXPECT_EQ(zx::channel::create(0, &pipe_client, &pipe_server), ZX_OK);

  llcpp::fuchsia::hardware::goldfish::PipeDevice::SyncClient pipe_device(std::move(channel));
  EXPECT_TRUE(pipe_device.OpenPipe(std::move(pipe_server)).ok());

  llcpp::fuchsia::hardware::goldfish::Pipe::SyncClient pipe(std::move(pipe_client));
  const size_t kSize = 3 * 4096;
  {
    auto result = pipe.SetBufferSize(kSize);
    ASSERT_TRUE(result.ok());
    EXPECT_EQ(result.Unwrap()->res, ZX_OK);
  }

  zx::vmo vmo;
  {
    auto result = pipe.GetBuffer();
    ASSERT_TRUE(result.ok());
    vmo = std::move(result.Unwrap()->vmo);
  }

  // Connect to pingpong service.
  constexpr char kPipeName[] = "pipe:pingpong";
  size_t bytes = strlen(kPipeName) + 1;
  EXPECT_EQ(vmo.write(kPipeName, 0, bytes), ZX_OK);

  {
    auto result = pipe.Write(bytes, 0);
    ASSERT_TRUE(result.ok());
    EXPECT_EQ(result.Unwrap()->res, ZX_OK);
    EXPECT_EQ(result.Unwrap()->actual, bytes);
  }

... (仅显示前 60 行)
```

- 判定: fp
- 备注: 真实 Fuchsia pipe 测试

---

## B031 · python · R5 · dup_5gram_ratio

- doc_id: `python_00000_027393`
- repo_path: `testing/test_awswrangler/test_athena.py`
- 触发详情: `dup_ratio=0.674`

```python
import logging

import pytest
import boto3

from awswrangler import Session
from awswrangler.exceptions import QueryCancelled, QueryFailed

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(levelname)s][%(name)s][%(funcName)s] %(message)s")
logging.getLogger("awswrangler").setLevel(logging.DEBUG)


@pytest.fixture(scope="module")
def cloudformation_outputs():
    response = boto3.client("cloudformation").describe_stacks(
        StackName="aws-data-wrangler-test-arena")
    outputs = {}
    for output in response.get("Stacks")[0].get("Outputs"):
        outputs[output.get("OutputKey")] = output.get("OutputValue")
    yield outputs


@pytest.fixture(scope="module")
def session():
    yield Session()


@pytest.fixture(scope="module")
def database(cloudformation_outputs):
    if "GlueDatabaseName" in cloudformation_outputs:
        database = cloudformation_outputs["GlueDatabaseName"]
    else:
        raise Exception(
            "You must deploy the test infrastructure using Cloudformation!")
    yield database


def test_query_cancelled(session, database):
    client_athena = boto3.client("athena")
    query_execution_id = session.athena.run_query(query="""
SELECT
rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(),
rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(),
rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(),
rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(),
rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(),
rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(),
rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(),
rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(),
rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(),
rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(),
rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(),
rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(),
rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(),
rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(),
rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(),
rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(),
rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(), rand(),
... (仅显示前 60 行)
```

- 判定: ok
- 备注: SQL rand() 列机械重复

---

## B032 · cpp · R5 · dup_5gram_ratio

- doc_id: `cpp_00000_028383`
- repo_path: `PochiVM/test_call_cpp_func.cpp`
- 触发详情: `dup_ratio=0.527`

```cpp
#include "gtest/gtest.h"

#include "pochivm.h"
#include "test_util_helper.h"
#include "codegen_context.hpp"

using namespace PochiVM;

TEST(SanityCallCppFn, Sanity_1)
{
    AutoThreadPochiVMContext apv;
    AutoThreadErrorContext arc;
    AutoThreadLLVMCodegenContext alc;

    thread_pochiVMContext->m_curModule = new AstModule("test");

    using FnPrototype = int(*)(TestClassA*, int);
    {
        auto [fn, c, v] = NewFunction<FnPrototype>("testfn");

        fn.SetBody(
                c->SetY(v + Literal<int>(1)),
                Return((*c).GetY() + Literal<int>(2))
        );
    }

    ReleaseAssert(thread_pochiVMContext->m_curModule->Validate());
    thread_pochiVMContext->m_curModule->PrepareForDebugInterp();
    thread_pochiVMContext->m_curModule->PrepareForFastInterp();

    {
        auto interpFn = thread_pochiVMContext->m_curModule->
                               GetDebugInterpGeneratedFunction<FnPrototype>("testfn");
        TestClassA a;
        int ret = interpFn(&a, 123);
        ReleaseAssert(a.m_y == 123 + 1);
        ReleaseAssert(ret == 123 + 3);
    }

    {
        FastInterpFunction<FnPrototype> interpFn = thread_pochiVMContext->m_curModule->
                               GetFastInterpGeneratedFunction<FnPrototype>("testfn");
        TestClassA a;
        int ret = interpFn(&a, 123);
        ReleaseAssert(a.m_y == 123 + 1);
        ReleaseAssert(ret == 123 + 3);
    }

    thread_pochiVMContext->m_curModule->EmitIR();

    {
        std::string _dst;
        llvm::raw_string_ostream rso(_dst /*target*/);
        thread_pochiVMContext->m_curModule->GetBuiltLLVMModule()->print(rso, nullptr);
        std::string& dump = rso.str();

        if (x_isDebugBuild)
        {
            AssertIsExpectedOutput(dump, "debug_before_opt");
        }
... (仅显示前 60 行)
```

- 判定: ok
- 备注: 用例骨架重复的 PochiVM 测试

---

## B033 · python · R5 · dup_5gram_ratio

- doc_id: `python_00000_003834`
- repo_path: `tests/integration/test_streaming_e2e.py`
- 触发详情: `dup_ratio=0.415`

```python
"""Streaming integration tests."""
# pylint:disable=no-self-use,invalid-name,too-many-arguments,too-few-public-methods,line-too-long
# pylint:disable=too-many-statements,too-many-locals,too-many-lines
import threading
import time
import json
from queue import Queue
from splitio.client.factory import get_factory
from tests.helpers.mockserver import SSEMockServer, SplitMockServer

try:  # try to import python3 names. fallback to python2
    from urllib.parse import parse_qs
except ImportError:
    from urlparse import parse_qs


class StreamingIntegrationTests(object):
    """Test streaming operation and failover."""

    def test_happiness(self):
        """Test initialization & splits/segment updates."""
        auth_server_response = {
            'pushEnabled': True,
            'token': ('<KEY>
                      '<KEY>'
                      '<KEY>'
                      '<KEY>'
                      '<KEY>'
                      '<KEY>'
                      'dGE6cHVibGlzaGVyc1wiXX0iLCJ4LWFibHktY2xpZW50SWQiOiJjbGllbnRJZCIsImV4c'
                      'CI6MTYwNDEwMDU5MSwiaWF0IjoxNjA0MDk2OTkxfQ.aP9BfR534K6J9h8gfDWg_CQgpz5E'
                      'vJh17WlOlAKhcD0')
        }

        split_changes = {
            -1: {
                'since': -1,
                'till': 1,
                'splits': [make_simple_split('split1', 1, True, False, 'on', 'user', True)]
            },
            1: {
                'since': 1,
                'till': 1,
                'splits': []
            }
        }

        segment_changes = {}
        split_backend_requests = Queue()
        split_backend = SplitMockServer(split_changes, segment_changes, split_backend_requests,
                                        auth_server_response)
        sse_requests = Queue()
        sse_server = SSEMockServer(sse_requests)

        split_backend.start()
        sse_server.start()
        sse_server.publish(make_initial_event())
        sse_server.publish(make_occupancy('control_pri', 2))
        sse_server.publish(make_occupancy('control_sec', 2))

... (仅显示前 60 行)
```

- 判定: fp
- 备注: 真实流式集成测试

---

## B034 · cpp · R5 · dup_5gram_ratio

- doc_id: `cpp_00000_010349`
- repo_path: `SIGMA/contig_reader.cpp`
- 触发详情: `dup_ratio=0.401`

```cpp
#include <cstdlib>
#include <cstdio>
#include <iostream>
#include <fstream>
#include <string.h>
#include "contig_reader.h"

#include "sigma.h"

ContigReader::~ContigReader() {}

AllReader::AllReader(){}

long int AllReader::read(const char* contigs_file, ContigMap* contigs) {
    int length = 0;
    long int assembly_size = 0;
    std::string id; 

    std::ifstream contigs_fp(contigs_file);
    
    if (contigs_fp.is_open()) {
        while(true){

           std::string line;

            if(!std::getline(contigs_fp, line)){
                if (length !=0 && length >= Sigma::contig_len_thr){
                    contigs -> insert(std::make_pair(id, new Contig(id, length)));
                //    std::cerr << length << "\n";
                //    std::cerr << id <<"\n";
                }

                assembly_size += length;
                break;
            }

            if(line[0] != '>'){
                length += (int) line.size();
            }

            else{

                assembly_size += length;
                if (length != 0 && length >= Sigma::contig_len_thr){
                    contigs -> insert(std::make_pair(id, new Contig(id, length)));
                //    std::cerr << id << "\n";
                 //   std::cerr << length << "\n";

                }
                id = line.substr(1, line.find(' ') - 1);
                length = 0;   
             } 
        }
        contigs_fp.close();
    } 
    
    else {
        fprintf(stderr, "Error opening file: %s\n", contigs_file);
        exit(EXIT_FAILURE);
    }
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 真实 contig 解析实现

---

## B035 · python · R5 · dup_5gram_ratio

- doc_id: `python_00000_004785`
- repo_path: `tests/test_observable/test_skip.py`
- 触发详情: `dup_ratio=0.589`

```python
import unittest

from reactivex import operators as ops
from reactivex.testing import ReactiveTest, TestScheduler

on_next = ReactiveTest.on_next
on_completed = ReactiveTest.on_completed
on_error = ReactiveTest.on_error
subscribe = ReactiveTest.subscribe
subscribed = ReactiveTest.subscribed
disposed = ReactiveTest.disposed
created = ReactiveTest.created


class TestSkip(unittest.TestCase):
    def test_skip_complete_after(self):
        scheduler = TestScheduler()
        xs = scheduler.create_hot_observable(
            on_next(70, 6),
            on_next(150, 4),
            on_next(210, 9),
            on_next(230, 13),
            on_next(270, 7),
            on_next(280, 1),
            on_next(300, -1),
            on_next(310, 3),
            on_next(340, 8),
            on_next(370, 11),
            on_next(410, 15),
            on_next(415, 16),
            on_next(460, 72),
            on_next(510, 76),
            on_next(560, 32),
            on_next(570, -100),
            on_next(580, -3),
            on_next(590, 5),
            on_next(630, 10),
            on_completed(690),
        )

        def create():
            return xs.pipe(ops.skip(20))

        results = scheduler.start(create)

        assert results.messages == [on_completed(690)]
        assert xs.subscriptions == [subscribe(200, 690)]

    def test_skip_complete_same(self):
        scheduler = TestScheduler()
        xs = scheduler.create_hot_observable(
            on_next(70, 6),
            on_next(150, 4),
            on_next(210, 9),
            on_next(230, 13),
            on_next(270, 7),
            on_next(280, 1),
            on_next(300, -1),
            on_next(310, 3),
            on_next(340, 8),
... (仅显示前 60 行)
```

- 判定: ok
- 备注: marble 测试事件块重复

---

## B036 · python · R5 · dup_5gram_ratio

- doc_id: `python_00000_007308`
- repo_path: `traffic_predict/model.py`
- 触发详情: `dup_ratio=0.500`

```python
# -*- coding:utf-8 -*-
import tensorflow as tf


class CNN:

    def __init__(self, save_or_load_path=None, trainable=True, learning_rate = 0.00002,timestep=9,road=189,predstep=1):
        self.trainable = trainable
        self.learning_rate = learning_rate
        self.road = road
        self.input_size = timestep * road
        self.output_size = predstep * road
        self.bottom = tf.placeholder(tf.float32, shape=[None, self.input_size], name='input')  # 25*2*6
        self.target = tf.placeholder(tf.float32, shape=[None, self.output_size], name='target')
        self.timestep = timestep

    def weight_variable(self,shape):
        initial = tf.truncated_normal(shape, stddev=0.1)
        return tf.Variable(initial)

    def bias_variable(self,shape):
        initial = tf.truncated_normal(shape, stddev=0.1)
        return initial

    def conv2d(self,x, W):
        return tf.nn.conv2d(x, W, strides=[1, 1, 1, 1], padding='SAME')

    def conv1d(self,x, W):
        return tf.nn.conv1d(x, W, stride=2, padding='SAME')

    def max_pool_2x2(self,x):
        return tf.nn.max_pool(x, ksize=[1, 2, 2, 1], strides=[1, 2, 2, 1], padding='SAME')

    def build_CNN(self, ):

        # conv first
        bottom = tf.reshape(self.bottom, [-1, self.road, self.timestep, 1])
        W_conv1 = self.weight_variable([3, 3, 1, 64])
        b_conv1 = self.bias_variable([64])
        h_conv1 = tf.nn.elu(self.conv2d(bottom, W_conv1) + b_conv1)
        h_pool1 = self.max_pool_2x2(h_conv1)

        h_flat3 = tf.reshape(h_pool1, [-1, 95 * 5 * 64])
        W_fc2 = self.weight_variable([95 * 5  * 64, 1200])
        b_fc2 = self.bias_variable([1200])
        h = tf.nn.elu(tf.matmul(h_flat3, W_fc2) + b_fc2)
        # h_flat3 = tf.reshape(h_pool3, [-1, 400])
        W_fc2 = self.weight_variable([1200, self.output_size])
        b_fc2 = self.bias_variable([self.output_size])
        self.predict = tf.nn.elu(tf.matmul(h, W_fc2) + b_fc2)


        global_step = tf.Variable(0, trainable=False)
        self.learning_rate = 0.0002 #tf.train.exponential_decay(0.001,  global_step,  500, 0.9,staircase=True)
        self.loss = tf.reduce_mean(tf.squared_difference(self.target, self.predict))
        self.accuracy = 1. - tf.reduce_mean(abs(self.target-self.predict)/self.target)
        self.trainop = tf.train.AdamOptimizer(self.learning_rate).minimize(self.loss, global_step=global_step)
        # self.trainop = tf.train.RMSPropOptimizer(self.learning_rate, 0.99, 0.0, 1e-6).minimize(self.loss)
        return self.predict

... (仅显示前 60 行)
```

- 判定: fp
- 备注: 真实交通流 CNN 模型

---

## B037 · cpp · R5 · dup_5gram_ratio

- doc_id: `cpp_00000_018978`
- repo_path: `sdk/cpp/tests/testsanitynctest.cpp`
- 触发详情: `dup_ratio=0.563`

```cpp
/// YANG Development Kit
// Copyright 2016 Cisco Systems. All rights reserved
//
////////////////////////////////////////////////////////////////
// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
//  Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.
//
//////////////////////////////////////////////////////////////////

#include <iostream>
#include "../core/src/path_api.hpp"
#include "config.hpp"
#include "catch.hpp"
#include "../core/src/netconf_provider.hpp"

//test_sanity_types begin

TEST_CASE("test_sanity_types_int8 ")
{
    std::string searchdir{TEST_HOME};
    ydk::path::Repository repo{TEST_HOME};

    ydk::NetconfServiceProvider sp{repo,"127.0.0.1", "admin", "admin",  12022};
    ydk::path::RootSchemaNode& schema = sp.get_root_schema();


    ydk::path::CodecService s{};

    auto & runner = schema.create("ydktest-sanity:runner", "");



    //get the root
    std::shared_ptr<const ydk::path::DataNode> data_root{&runner.root()};

    REQUIRE( data_root != nullptr );

    //first delete
    std::shared_ptr<ydk::path::Rpc> delete_rpc { schema.rpc("ydk:delete") };

    auto xml = s.encode(runner, ydk::EncodingFormat::XML, false);

    delete_rpc->input().create("entity", xml);

    //call delete
    (*delete_rpc)(sp);
... (仅显示前 60 行)
```

- 判定: ok
- 备注: 按类型复制的 sanity 测试用例

---

## B038 · python · R5 · dup_5gram_ratio

- doc_id: `python_00000_009546`
- repo_path: `nuage_tempest_plugin/tests/api/test_nuage_ports.py`
- 触发详情: `dup_ratio=0.591`

```python
# Copyright 2017 NOKIA
# All Rights Reserved.

from netaddr import IPNetwork
import testtools

from tempest.common import waiters
from tempest.lib import exceptions
from tempest.scenario import manager
from tempest.test import decorators

from nuage_tempest_plugin.lib.test.nuage_test import NuageAdminNetworksTest
from nuage_tempest_plugin.lib.test.nuage_test import NuageBaseTest
from nuage_tempest_plugin.lib.topology import Topology
from nuage_tempest_plugin.lib.utils import constants
from nuage_tempest_plugin.services.nuage_client import NuageRestClient

CONF = Topology.get_conf()
LOG = Topology.get_logger(__name__)


class PortsTest(NuageBaseTest, NuageAdminNetworksTest,
                manager.NetworkScenarioTest):
    @classmethod
    def setup_clients(cls):
        super(PortsTest, cls).setup_clients()
        cls.vsd_client = NuageRestClient()

    def show_port(self, port_id):
        """Wrapper utility that shows a given port."""
        body = self.ports_client.show_port(port_id)
        return body['port']

    def _create_server(self, name, network, port_id=None):
        keypair = self.create_keypair()
        network = {'uuid': network['id']}
        if port_id is not None:
            network['port'] = port_id
        return self.create_server(
            name=name,
            networks=[network],
            key_name=keypair['name'],
            wait_until='ACTIVE')

    def _delete_server(self, server_id, clients=None):
        if clients is None:
            clients = self.os_primary
        clients.servers_client.delete_server(server_id)
        waiters.wait_for_server_termination(clients.servers_client, server_id)

    @decorators.attr(type='smoke')
    def test_nuage_dhcp_port_create_check_status(self):
        network = self.create_network()
        self.create_subnet(network, cidr=IPNetwork("10.0.0.0/24"),
                           mask_bits=24)
        filters = {
            'device_owner': 'network:dhcp:nuage',
            'network_id': network['id']
        }
        dhcp_port = self.ports_client.list_ports(**filters)['ports'][0]
... (仅显示前 60 行)
```

- 判定: ok
- 备注: 场景测试步骤高度重复

---

## B039 · javascript · R5 · dup_5gram_ratio

- doc_id: `javascript_00000_001540`
- repo_path: `test/flow_node_parser/sample_data.js`
- 触发详情: `dup_ratio=0.470`

```javascript
module.exports.ProcessWithMixedFlowNodes = {
  id: 'process_engine_io_release',
  name: 'process_engine_io_release',
  isExecutable: 'true',
  'bpmn:laneSet': {
    'bpmn:lane': {
      id: 'Lane_1xzf0d3',
      name: 'Release Manager',
      'bpmn:flowNodeRef': ['release_durchfuehren',
        'ExclusiveSplitGateway_1',
        'EndEvent_0y6uwzm',
        'ParallelJoinGateway_1',
        'ParallelSplitGateway_1',
        'EndEvent_0eie6q6',
        'Task_1tfjjzx',
        'Task_0a4b1bm',
        'Task_0bbikg1',
        'ExclusiveJoinGateway_1',
        'ausserordentlicher_start',
        'jeden_donnerstag_start'
      ]
    }
  },
  'bpmn:userTask': {
    id: 'release_durchfuehren',
    name: 'Release durchführen?',
    'camunda:formKey': 'Form Key',
    'bpmn:extensionElements': {
      'camunda:formData': {
        'camunda:formField': {
          id: 'release_durchfuehren',
          label: 'Soll ein process-engine.io Release erstellt werden? ',
          type: 'boolean',
          defaultValue: ''
        }
      },
      'camunda:properties': {
        'camunda:property': {
          name: 'preferredControl',
          value: 'confirm'
        }
      }
    },
    'bpmn:incoming': 'SequenceFlow_0c373kd',
    'bpmn:outgoing': 'SequenceFlow_1oy0eez'
  },
  'bpmn:exclusiveGateway': [{
    id: 'ExclusiveSplitGateway_1',
    name: '',
    'bpmn:extensionElements': {
      'camunda:formData': ''
    },
    'bpmn:incoming': 'SequenceFlow_1oy0eez',
    'bpmn:outgoing': ['SequenceFlow_0qg5z1e', 'SequenceFlow_1ukf8v1']
  }, {
    id: 'ExclusiveJoinGateway_1',
    name: '',
    'bpmn:incoming': ['SequenceFlow_0qg5z1e', 'SequenceFlow_0z1m3md'],
    'bpmn:outgoing': 'SequenceFlow_07juolu'
  }],
... (仅显示前 60 行)
```

- 判定: ok
- 备注: BPMN 测试夹具数据

---

## B040 · javascript · R5 · dup_5gram_ratio

- doc_id: `javascript_00000_005359`
- repo_path: `tools/generator-fluid/test/testApp.js`
- 触发详情: `dup_ratio=0.398`

```javascript
/*!
 * Copyright (c) Microsoft Corporation. All rights reserved.
 * Licensed under the MIT License.
 */

const path = require("path");
const assert = require("yeoman-assert");
const helpers = require("yeoman-test");
const shell = require('shelljs');

describe("Yo fluid", function () {
    // increasing the timeout, since generation can sometimes exceed the default 2000ms.
    this.timeout(10000);

    describe("Unit", () => {
        describe("View - React - advanced", () => {
            let runContext;
            let oldCwd;
            before(() => {
                oldCwd = process.cwd();
                runContext = helpers.run(path.join(__dirname, "../app/index.js"))
                    .withPrompts({
                        dataObjectName: "foobar",
                        viewFramework: "react",
                        scaffolding: "advanced",
                    });
                return runContext;
            });

            it("Produces the expected files", () => {
                const expectedFiles = [
                    "src/dataObject.tsx",
                    "src/index.ts",
                    "src/interface.ts",
                    "src/view.tsx",
                    ".gitignore",
                    ".npmrc",
                    "jest-puppeteer.config.js",
                    "jest.config.js",
                    "package.json",
                    "README.md",
                    "tsconfig.json",
                    "webpack.config.js",
                ]
                assert.file(expectedFiles);

                const unexpectedFiles = [
                    "src/dataObject.ts",
                    "src/view.ts",
                ]
                assert.noFile(unexpectedFiles);
            });

            after(() => {
                process.chdir(oldCwd);
                runContext.cleanTestDirectory();
            });
        });

        describe("View - React - beginner", () => {
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 真实 yeoman 生成器测试

---

## B041 · python · R4 · tree_sitter_error_ratio

- doc_id: `python_00000_012669`
- repo_path: `python/random-videogame-generator.py`
- 触发详情: `node_ratio=0.0491 byte_ratio=1.0000`

```python
print("Are you trying to find new videogames to play?")
print("let me help you!")
print("do you like shooting games, yes or no")
shooting=input()
if shooting = "yes"
  print("do you like battle royale games?")
  br=input()
    if br="yes"
      print("you should try out call of duty!")
    else if br="no"
      print("you should try overwatch!")
  else if shooting="no"
    print("do you like sports games, yes or no")
    sports=input()
    if sports="yes"
      print("try out Fifa or NBA2k!")
      else if sports="no"
        print("I know, try out rocket league!")
```

- 判定: ok
- 备注: 语法错误（if 缺冒号、缩进错乱），无有效代码

---

## B042 · cpp · R4 · tree_sitter_error_ratio

- doc_id: `cpp_00000_007089`
- repo_path: `libs/storage/include/nil/filecoin/storage/proofs/post/election/vanilla.hpp`
- 触发详情: `node_ratio=0.0095 byte_ratio=0.9590`

```cpp
//---------------------------------------------------------------------------//
//  MIT License
//
//  Copyright (c) 2020-2021 <NAME> <<EMAIL>>
//  Copyright (c) 2020-2021 <NAME> <<EMAIL>>

//
//  Permission is hereby granted, free of charge, to any person obtaining a copy
//  of this software and associated documentation files (the "Software"), to deal
//  in the Software without restriction, including without limitation the rights
//  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//  copies of the Software, and to permit persons to whom the Software is
//  furnished to do so, subject to the following conditions:
//
//  The above copyright notice and this permission notice shall be included in all
//  copies or substantial portions of the Software.
//
//  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//  SOFTWARE.
//---------------------------------------------------------------------------//

#ifndef FILECOIN_STORAGE_PROOFS_POST_ELECTION_VANILLA_HPP
#define FILECOIN_STORAGE_PROOFS_POST_ELECTION_VANILLA_HPP

#include <boost/log/trivial.hpp>

#include <nil/crypto3/hash/sha2.hpp>

#include <algorithm>
#include <nil/filecoin/storage/proofs/core/merkle/proof.hpp>
#include <nil/filecoin/storage/proofs/core/btree/map.hpp>
#include <nil/filecoin/storage/proofs/core/parameter_cache.hpp>
#include <nil/filecoin/storage/proofs/core/sector.hpp>

namespace nil {
    namespace filecoin {
        namespace post {
            namespace election {
                struct SetupParams {
                    /// Size of the sector in bytes.
                    std::uint64_t sector_size;
                    std::size_t challenge_count;
                    std::size_t challenged_nodes;
                };

                struct PublicParams : public parameter_set_metadata {
                    virtual std::string identifier() const override {
                        return "ElectionPoSt::PublicParams{{sector_size: " + sector_size +
                               ", count: " + challenge_count + ", nodes: " + challenged_nodes + "}}";
                    }

                    /// Size of the sector in bytes.
                    std::uint64_t sector_size;
                    std::size_t challenge_count;
                    std::size_t challenged_nodes;
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 有效 C++ 头文件，指标噪声

---

## B043 · javascript · R4 · tree_sitter_error_ratio

- doc_id: `javascript_00000_008249`
- repo_path: `src/pages/about.js`
- 触发详情: `node_ratio=0.0043 byte_ratio=0.8825`

```javascript
import React from "react"
import AboutItems from "../components/AboutItems"
import Image1 from "./../images/author.png"
import MainLayout from "../layouts/MainLayout"

const About = () => {
  return (
    <MainLayout id="about">
      <div className="grid l-grid-height">
        <AboutItems headshot={Image1} />

        <div className="l-grid-right u-padding u-margin-top-medium text-color-primary sm-right-grid">
          <p className="u-justify-text u-text-height">
          Hello! Welcome to my personal space. <br/>
          I’m <NAME>, a passionate self-taught <strong>FrontEnd Developer</strong>  base in Lagos, Nigeria.
          Knowing that technology makes life easier, I create web solutions that are mobile-friendly, 
          accessible, easy to use and with great user experience using core web technologies HTML, CSS, 
          JavaScript (framework is React Js) and In addition I’ve worked with Wordpress, Webflow and 
          SquareSpace.
          </p>

          <p className="u-margin-top-smaller u-justify-text u-text-height">
          Am also a <strong>Community Manager and tech Advocate</strong>  that is passionate about tech 
          communities and involving more women in technology and I also speak at 
          tech meetups/conferences.
          </p>

          <p className="u-margin-top-smaller u-justify-text u-text-height">
          Apart from building what people can use, my other passion is dancing, 
          traveling and taking pictures. So whether you're looking for a web developer
           to start a project, a fellow dev looking for a collaboration, or just want to 
           chat, <strong><a href="mailto:<EMAIL>" className="a-link">shoot me a message.</a></strong>  I'd love to hear from you.

          </p>
        </div>
      </div>
    </MainLayout>
  )
}

export default About;

```

- 判定: fp
- 备注: 有效 React 页面组件

---

## B044 · cpp · R4 · tree_sitter_error_ratio

- doc_id: `cpp_00000_002023`
- repo_path: `opencascade/STEPEdit_EditSDR.hxx`
- 触发详情: `node_ratio=0.0623 byte_ratio=0.0220`

```cpp
// Created on: 1998-07-29
// Created by: <NAME>
// Copyright (c) 1998-1999 <NAME>
// Copyright (c) 1999-2014 OPEN CASCADE SAS
//
// This file is part of Open CASCADE Technology software library.
//
// This library is free software; you can redistribute it and/or modify it under
// the terms of the GNU Lesser General Public License version 2.1 as published
// by the Free Software Foundation, with special exception defined in the file
// OCCT_LGPL_EXCEPTION.txt. Consult the file LICENSE_LGPL_21.txt included in OCCT
// distribution for complete text of the license and disclaimer of any warranty.
//
// Alternatively, this file may be used under the terms of Open CASCADE
// commercial license or contractual agreement.

#ifndef _STEPEdit_EditSDR_HeaderFile
#define _STEPEdit_EditSDR_HeaderFile

#include <Standard.hxx>
#include <Standard_Type.hxx>

#include <IFSelect_Editor.hxx>
#include <Standard_Boolean.hxx>
#include <Standard_Integer.hxx>
class TCollection_AsciiString;
class IFSelect_EditForm;
class TCollection_HAsciiString;
class Standard_Transient;
class Interface_InterfaceModel;


class STEPEdit_EditSDR;
DEFINE_STANDARD_HANDLE(STEPEdit_EditSDR, IFSelect_Editor)

//! EditSDR is an Editor fit for a Shape Definition Representation
//! which designates a Product Definition
class STEPEdit_EditSDR : public IFSelect_Editor
{

public:

  
  Standard_EXPORT STEPEdit_EditSDR();
  
  Standard_EXPORT TCollection_AsciiString Label() const Standard_OVERRIDE;
  
  Standard_EXPORT Standard_Boolean Recognize (const Handle(IFSelect_EditForm)& form) const Standard_OVERRIDE;
  
  Standard_EXPORT Handle(TCollection_HAsciiString) StringValue (const Handle(IFSelect_EditForm)& form, const Standard_Integer num) const Standard_OVERRIDE;
  
  Standard_EXPORT Standard_Boolean Apply (const Handle(IFSelect_EditForm)& form, const Handle(Standard_Transient)& ent, const Handle(Interface_InterfaceModel)& model) const Standard_OVERRIDE;
  
  Standard_EXPORT Standard_Boolean Load (const Handle(IFSelect_EditForm)& form, const Handle(Standard_Transient)& ent, const Handle(Interface_InterfaceModel)& model) const Standard_OVERRIDE;




  DEFINE_STANDARD_RTTIEXT(STEPEdit_EditSDR,IFSelect_Editor)

... (仅显示前 60 行)
```

- 判定: fp
- 备注: 有效 C++ 声明，导出宏造成解析误报

---

## B045 · python · R4 · tree_sitter_error_ratio

- doc_id: `python_00000_027720`
- repo_path: `Aula_8/Aula8.py`
- 触发详情: `node_ratio=0.0328 byte_ratio=0.1285`

```python
#Tuplas
numeros = [1,2,4,5,6,7,8,9] #lista
usuario = {'Nome':'Mateus' , 'senha':<PASSWORD> } #dicionario
pessoa = ('Mateus' , 'Alves' , 16 , 14 , 90) #tupla

print(numeros)
print(usuario)
print(pessoa)

numeros[1] = 8

usuario['senha'] = <PASSWORD>
```

- 判定: fp
- 备注: 有效教学代码，占位符导致解析失败

---

## B046 · cpp · R4 · tree_sitter_error_ratio

- doc_id: `cpp_00000_006741`
- repo_path: `src/slam/Debug.cpp`
- 触发详情: `node_ratio=0.0006 byte_ratio=1.0000`

```cpp
/*
								+-----------------------------------+
								|                                   |
								| ***  Debugging functionality  *** |
								|                                   |
								|  Copyright  (c) -t<NAME>- 2015  |
								|                                   |
								|             Debug.cpp             |
								|                                   |
								+-----------------------------------+
*/

/**
 *	@file src/slam/Debug.cpp
 *	@brief basic debugging functionality
 *	@author -<NAME>-
 *	@date 2015-10-07
 */

#include "slam/Debug.h"
#include <csparse/cs.hpp>
#include "slam/Tga.h"
#include "slam/Parser.h"
#include "slam/BlockMatrix.h"
#include <math.h>
#include <cmath>

/*
 *								=== globals ===
 */

#if !defined(_WIN32) && !defined(_WIN64)

#include <stdio.h>
#include <ctype.h>
#include <string.h> // sprintf

bool _finite(double x)
{
#ifdef __FAST_MATH__
	// handle https://gcc.gnu.org/bugzilla/show_bug.cgi?id=25975

	char p_s_str[256];
	size_t l = sprintf(p_s_str, "%f", x); // total number of characters written is returned, this count does not include the additional null
	//size_t l = strlen(p_s_str);
	std::transform(p_s_str, p_s_str + l, p_s_str, tolower);
	return !strstr(p_s_str, "nan") && !strstr(p_s_str, "ind") && !strstr(p_s_str, "inf"); // https://en.wikipedia.org/wiki/NaN#Display
#else // __FAST_MATH__
	//return isfinite(x); // math.h, did not work in some later versions of g++
	return std::isfinite(x); // cmath, should work
#endif // __FAST_MATH__
}

bool _isnan(double x)
{
#ifdef __FAST_MATH__
	// handle https://gcc.gnu.org/bugzilla/show_bug.cgi?id=25975

	char p_s_str[256];
	size_t l = sprintf(p_s_str, "%f", x); // total number of characters written is returned, this count does not include the additional null
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 有效 C++ 调试模块

---

## B047 · cpp · R4 · tree_sitter_error_ratio

- doc_id: `cpp_00000_014114`
- repo_path: `src/Zynga/CodeBase/V1/File/Functions.hh`
- 触发详情: `node_ratio=0.1000 byte_ratio=0.5365`

```cpp
<?hh // strict

namespace Zynga\CodeBase\V1\File;

use Zynga\CodeBase\V1\File;
use Zynga\CodeBase\V1\Code\Code_Method;

class Functions {
  private File $_parent;
  private Map<string, Code_Method> $_functions;

  public function __construct(File $parent) {
    $this->_parent = $parent;
    $this->_functions = Map {};
  }

  public function add(string $name, Code_Method $method): bool {
    $this->_functions->set($name, $method);
    return true;
  }

  public function getAll(): Map<string, Code_Method> {
    return $this->_functions;
  }

}
```

- 判定: fp
- 备注: 有效 Hack 代码

---

## B048 · python · R4 · tree_sitter_error_ratio

- doc_id: `python_00000_009207`
- repo_path: `src/fix_code_1.py`
- 触发详情: `node_ratio=0.0250 byte_ratio=0.0629`

```python
#############################
# Collaborators: (enter people or resources who/that helped you)
# If none, write none
#
#
#############################

base = input('Enter the base: ")
height =

area =    # Calculate the area of the triangle
print("The area of the triangle is (area).")
```

- 判定: ok
- 备注: 残缺练习代码（引号未闭合、赋值缺失）

---

## B049 · javascript · R4 · tree_sitter_error_ratio

- doc_id: `javascript_00000_023063`
- repo_path: `app/containers/MainMine.js`
- 触发详情: `node_ratio=0.0359 byte_ratio=0.9044`

```javascript
import React, {Component} from 'react';
import {StatusBar, StyleSheet, View} from 'react-native';
import Styles from '../constants/Styles';

export default class MainMine extends Component<Props> {

    static navigationOptions = ({navigation}) => ({
        headerTitle: '我的',
        headerTitleStyle: Styles.titleStyle,
        headerStyle: Styles.titleBarStyle,
        gesturesEnabled: true
    });

    render() {
        return <View style={styles.container}>
            <StatusBar
                translucent={false}
                barStyle={'dark-content'}
                networkActivityIndicatorVisible={true}/>
        </View>;
    }
}

const styles = StyleSheet.create({
    container: {
        flex: 1
    }
});
```

- 判定: fp
- 备注: 有效 React Native 组件

---

## B050 · cpp · R4 · tree_sitter_error_ratio

- doc_id: `cpp_00000_015515`
- repo_path: `benchmark_apps/elmerfem/ElmerGUI/Application/twod/twodview.cpp`
- 触发详情: `node_ratio=0.0025 byte_ratio=0.0608`

```cpp
/*****************************************************************************
 *                                                                           *
 *  Elmer, A Finite Element Software for Multiphysical Problems              *
 *                                                                           *
 *  Copyright 1st April 1995 - , CSC - IT Center for Science Ltd., Finland   *
 *                                                                           *
 *  This program is free software; you can redistribute it and/or            *
 *  modify it under the terms of the GNU General Public License              *
 *  as published by the Free Software Foundation; either version 2           *
 *  of the License, or (at your option) any later version.                   *
 *                                                                           *
 *  This program is distributed in the hope that it will be useful,          *
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of           *
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the            *
 *  GNU General Public License for more details.                             *
 *                                                                           *
 *  You should have received a copy of the GNU General Public License        *
 *  along with this program (in file fem/GPL-2); if not, write to the        *
 *  Free Software Foundation, Inc., 51 Franklin Street, Fifth Floor,         *
 *  Boston, MA 02110-1301, USA.                                              *
 *                                                                           *
 *****************************************************************************/

/*****************************************************************************
 *                                                                           *
 *  ElmerGUI TwodView                                                        *
 *                                                                           *
 *****************************************************************************
 *                                                                           *
 *  Authors: <NAME>, <NAME> and <NAME>                   *
 *  Email:   <EMAIL>                                         *
 *  Web:     http://www.csc.fi/elmer                                         *
 *  Address: CSC - IT Center for Science Ltd.                                *
 *           Keilaranta 14                                                   *
 *           02101 Espoo, Finland                                            *
 *                                                                           *
 *  Original Date: 15 Mar 2008                                               *
 *                                                                           *
 *****************************************************************************/
#include <QAction>
#include <QIcon>
#include <QMenu>
#include <QMenuBar>
#include <QStatusBar>
#include <QFileDialog>
#include <QMessageBox>
#include <QDockWidget>
#include <iostream>

#include "twodview.h"
#include "renderarea.h"
#include "curveeditor.h"

using namespace std;

TwodView::TwodView(QWidget *parent)
  : QMainWindow(parent)
{
  renderArea = new RenderArea(this);
  setCentralWidget(renderArea);
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 有效 Elmer GUI 代码

---

## B051 · javascript · R4 · tree_sitter_error_ratio

- doc_id: `javascript_00000_025291`
- repo_path: `newIDE/app/src/EventsSheet/ParameterFields/VariableField.js`
- 触发详情: `node_ratio=0.0379 byte_ratio=1.0000`

```javascript
// @flow
import OpenInNew from 'material-ui/svg-icons/action/open-in-new';

import React, { Component } from 'react';
import AutoComplete from 'material-ui/AutoComplete';
import RaisedButton from 'material-ui/RaisedButton';
import { enumerateVariables } from './EnumerateVariables';
import { type ParameterFieldProps } from './ParameterFieldProps.flow';
import { defaultAutocompleteProps } from '../../UI/AutocompleteProps';
import classNames from 'classnames';
import { icon } from '../EventsTree/ClassNames';

const styles = {
  container: {
    display: 'flex',
    alignItems: 'baseline',
  },
  moreButton: {
    marginLeft: 10,
  },
};

type Props = {
  ...ParameterFieldProps,
  variablesContainer: ?gdVariablesContainer,
  onOpenDialog: ?() => void,
};

type State = {|
  focused: boolean,
  text: ?string,
|};

export default class VariableField extends Component<Props, State> {
  state = { focused: false, text: null };

  _description: ?string;
  _field: ?AutoComplete;
  _variableNames: Array<string> = [];

  constructor(props: Props) {
    super(props);

    const { parameterMetadata } = this.props;
    this._description = parameterMetadata
      ? parameterMetadata.getDescription()
      : undefined;

    this._loadNamesFrom(props);
  }

  forceUpdateVariables() {
    this._loadNamesFrom(this.props);
  }

  focus() {
    if (this._field) this._field.focus();
  }

  componentWillReceiveProps(newProps: Props) {
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 有效 Flow 组件

---

## B052 · javascript · R4 · tree_sitter_error_ratio

- doc_id: `javascript_00000_006215`
- repo_path: `js/noms/src/http-batch-store.js`
- 触发详情: `node_ratio=0.0364 byte_ratio=0.6036`

```javascript
// @flow

// Copyright 2016 <NAME>, Inc. All rights reserved.
// Licensed under the Apache License, version 2.0:
// http://www.apache.org/licenses/LICENSE-2.0

import Hash from './hash.js';
import RemoteBatchStore from './remote-batch-store.js';
import type {UnsentReadMap} from './remote-batch-store.js';
import type {FetchOptions} from './fetch.js';
import type {ChunkStream} from './chunk-serializer.js';
import {serialize, deserializeChunks} from './chunk-serializer.js';
import {emptyChunk} from './chunk.js';
import {
  fetchUint8Array as fetchUint8ArrayWithoutVersion,
  fetchText as fetchTextWithoutVersion,
  HTTPError,
} from './fetch.js';
import {notNull} from './assert.js';
import nomsVersion from './version.js';

const HTTP_STATUS_CONFLICT = 409;
const versionHeader = 'x-noms-vers';

type RpcStrings = {
  getRefs: string,
  root: string,
  writeValue: string,
};

const versionOptions = {
  headers: {
    [versionHeader]: nomsVersion,
  },
};

function fetchText(url: string, options: FetchOptions) {
  return fetchTextWithoutVersion(url, mergeOptions(options, versionOptions));
}

function fetchUint8Array(url: string, options: FetchOptions) {
  return fetchUint8ArrayWithoutVersion(url, mergeOptions(options, versionOptions));
}

const readBatchOptions = {
  method: 'POST',
  headers: {
    'Content-Type': 'application/x-www-form-urlencoded',
  },
};

export default class HttpBatchStore extends RemoteBatchStore {
  _rpc: RpcStrings;

  constructor(urlparam: string, maxReads: number = 5, fetchOptions: FetchOptions = {}) {
    const [url, params] = separateParams(urlparam);
    const rpc = {
      getRefs: url + '/getRefs/' + params,
      root: url + '/root/' + params,
      writeValue: url + '/writeValue/' + params,
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 有效 JS 存储层实现

---

## B053 · javascript · R4 · tree_sitter_error_ratio

- doc_id: `javascript_00000_029670`
- repo_path: `packages/tessellate-bundler/src/script-builder/index.js`
- 触发详情: `node_ratio=0.0242 byte_ratio=0.0770`

```javascript
// @flow

import uuid from 'uuid';
import logger from '../logger';
import { camelCase } from 'change-case';
import fragmentScript from './FragmentScript';
import createElementScript from './CreateElementScript';
import { Problem } from 'tessellate-server';

const log = logger('script-builder');

type ReactScript = {
  script: string,
  props: Object,
  imports: Object
};

type PropsType = { [key: string]: any };
type ImportsType = { [key: string]: Array<string> | string };

class ElementProblem extends Problem {
  constructor(detail: string) {
    super({ title: 'TessellateElement error.', detail, status: 400 });
  }
}

export function build(element: TessellateElement): string {
  log.debug('Build fragment script...');
  const { script, props, imports } = toReactScript(element);
  return fragmentScript({ reactElement: script, rootID: uuid.v4(), props, imports });
}

function toReactScript(
  element: TessellateElement | string,
  props: PropsType = {},
  imports: ImportsType = {}
): ReactScript {
  // Atomic element, e.g. string content of a headline.
  if (typeof element === 'string') return { script: `\`${element}\``, props, imports };

  const { className } = parseElementType(element, imports);
  const id = uuid.v4();
  props[id] = element.props;

  const children = toReactScripts(element.children, props, imports);

  const { childScripts, childProps } = children.reduce(
    ({ childScripts, childProps }, { script, props }) => ({
      childScripts: childScripts.concat(script),
      childProps: Object.assign(childProps, props)
    }),
    { childScripts: [], childProps: {} }
  );

  const script = createElementScript({ className, propsId: id, children: childScripts });

  return { script, props: Object.assign(props, childProps), imports };
}

function toReactScripts(
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 有效 Flow 脚本构建器

---

## B054 · javascript · R4 · tree_sitter_error_ratio

- doc_id: `javascript_00000_001125`
- repo_path: `src/Components/School Exam/State Board.js`
- 触发详情: `node_ratio=0.0416 byte_ratio=0.0571`

```javascript
import React from "react"
import "./State Board.css"
import sb from "../../imgers/up board.jpeg"
const StateBoard=()=>{
    return(
        <div>
            <div className="navs"> 
            <h2> Welcome to State Board</h2>
               State Board
            <p1> Download all Class 10th and Class 12th previous year question paper of all Board </p1></div>
             <h4>Uttar Pradesh Board</h4>
             <div style={{display:"flex",marginLeft:"10%" ,marginRight:"10%"}}>
             <div class="card" style={{width:"20rem",height:"25rem"}}>
                 <img src={sb} className="img2" alt="..."/>
  <div class="card-body">
    <h5 class="card-title">Class 10</h5>
    <p class="card-text">Here You will get all previous year question paper of class 10th up board </p>
    <a href="#" class="btn btn-primary">Open Questions </a>
  </div>
</div>
<div style={{display:"flex",marginLeft:"10%" ,marginRight:"10%"}}>  
<div class="card" style={{width:"20rem",height:"25rem"}}>
                 <img src={sb} className="img2" alt="..."/>
  <div class="card-body">
    <h5 class="card-title">Class 12</h5>
    <p class="card-text">Here You will get all previous year question paper of class 12th up board </p>
    <a href="#" class="btn btn-primary">Open Questions </a>
  </div>
</div> </div>

             </div>
            
            
        </div>
    )
}
export default StateBoard;
```

- 判定: fp
- 备注: 真实 React 页面组件，仅少量 JSX 噪声

---

## B055 · python · R4 · tree_sitter_error_ratio

- doc_id: `python_00000_020290`
- repo_path: `moist.py`
- 触发详情: `node_ratio=0.0122 byte_ratio=0.0595`

```python
Script to read temperature data from the DHT11:
# Importeer Adafruit DHT bibliotheek.
import Adafruit_DHT
import time
als = True
while als: 
    humidity, temperature = Adafruit_DHT.read_retry(Adafruit_DHT.DHT11, 4) #on gpio pin 4 or pin 7
    if humidity is not None and temperature is not None:
      humidity = round(humidity, 2)
      temperature = round(temperature, 2)
      print 'Temperature = {0:0.1f}*C  Humidity = {1:0.1f}%'.format(temperature, humidity)
    else:
      print 'can not connect to the sensor!'
    time.sleep(60) # read data every minute
    
Update from the Script above with modification of writing the data to a CSV.file:
# Importeer Adafruit DHT bibliotheek.
#time.strftime("%I:%M:%S")
import Adafruit_DHT
import time
import csv
import sys
csvfile = "temp.csv"
als = True
while als: 
    humidity, temperature = Adafruit_DHT.read_retry(Adafruit_DHT.DHT11, 4) # gpio pin 4 or pin number 7
    if humidity is not None and temperature is not None:
      humidity = round(humidity, 2)
      temperature = round(temperature, 2)
      print 'Temperature = {0:0.1f}*C  Humidity = {1:0.1f}%'.format(temperature, humidity)
    else:
      print 'can not connect to the sensor!'
    timeC = time.strftime("%I")+':' +time.strftime("%M")+':'+time.strftime("%S")
    data = [temperature, timeC]

    with open(csvfile, "a")as output:
        writer = csv.writer(output, delimiter=",", lineterminator = '\n')
        writer.writerow(data)
    time.sleep(6) # update script every 60 seconds
    
Script to read data from the CSV and display it in a graph:

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.animation as animation
from datetime import datetime

fig = plt.figure()
rect = fig.patch
rect.set_facecolor('#0079E7')
def animate(i):
    ftemp = 'temp.csv'
    fh = open(ftemp)
    temp = list()
    timeC = list()
    for line in fh:
        pieces = line.split(',')
        degree = pieces[0]
        timeB=  pieces[1]
        timeA= timeB[:8]
... (仅显示前 60 行)
```

- 判定: ok
- 备注: 多段脚本与说明混排、py2 print，无法作为有效代码

---

## B056 · cpp · R4 · tree_sitter_error_ratio

- doc_id: `cpp_00000_003817`
- repo_path: `Systems/Engine/Area.hpp`
- 触发详情: `node_ratio=0.0056 byte_ratio=0.1192`

```cpp
///////////////////////////////////////////////////////////////////////////////
///
/// \file Area.hpp
/// 
///
/// Authors: <NAME>, <NAME>
/// Copyright 2010-2012, DigiPen Institute of Technology
///
///////////////////////////////////////////////////////////////////////////////
#pragma once

namespace Zero
{

class Area;

namespace Events
{
DeclareEvent(AreaChanged);
}

/// Sent when an area component's size or origin changes.
class AreaEvent : public Event
{
public:
  ZilchDeclareType(AreaEvent, TypeCopyMode::ReferenceType);

  /// The area component that triggered this event.
  Area* mArea;
};

class Area : public Component
{
public:
  ZilchDeclareType(Area, TypeCopyMode::ReferenceType);
  
  //Component Interface
  void Serialize(Serializer& stream) override;
  void Initialize(CogInitializer& initializer) override;
  void SetDefaults() override;
  void DebugDraw() override;

  /// Location of the Origin of the Area
  Location::Enum GetOrigin();
  void SetOrigin(Location::Enum type);

  /// Size of the Area
  Vec2 GetSize();
  void SetSize(Vec2 newSize);

  /// Local space Aabb for the area
  Aabb GetLocalAabb();
  /// World space Aabb for the area
  Aabb GetAabb();

  /// Offset of the given location in local space
  Vec2 LocalOffsetOf(Location::Enum location);
  Vec2 OffsetOfOffset(Location::Enum location);

  // Interanls
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 有效引擎组件头文件，解析噪声

---

## B057 · javascript · R4 · tree_sitter_error_ratio

- doc_id: `javascript_00000_024943`
- repo_path: `amf-client/shared/src/test/resources/org/raml/parser/types/builtin/array/output.txt.js`
- 触发详情: `node_ratio=0.0325 byte_ratio=0.1773`

```javascript
Model: file://amf-client/shared/src/test/resources/org/raml/parser/types/builtin/array/input.raml
Profile: RAML 1.0
Conforms? false
Number of results: 5

Level: Violation

- Source: http://a.ml/vocabularies/amf/validation#example-validation-error
  Message: employees[0].age should be >= 0
employees[1].email should match pattern "^.+@.+\..+$"
employees[2].name should be string

  Level: Violation
  Target: file://amf-client/shared/src/test/resources/org/raml/parser/types/builtin/array/input.raml#/declarations/types/Office/example/default-example
  Property: file://amf-client/shared/src/test/resources/org/raml/parser/types/builtin/array/input.raml#/declarations/types/Office/example/default-example
  Position: Some(LexicalInformation([(19,12)-(42,13)]))
  Location: file://amf-client/shared/src/test/resources/org/raml/parser/types/builtin/array/input.raml

- Source: http://a.ml/vocabularies/amf/validation#example-validation-error
  Message: should NOT have fewer than 2 items
  Level: Violation
  Target: file://amf-client/shared/src/test/resources/org/raml/parser/types/builtin/array/input.raml#/declarations/types/array/Colors/example/bad-min
  Property: file://amf-client/shared/src/test/resources/org/raml/parser/types/builtin/array/input.raml#/declarations/types/array/Colors/example/bad-min
  Position: Some(LexicalInformation([(49,15)-(49,21)]))
  Location: file://amf-client/shared/src/test/resources/org/raml/parser/types/builtin/array/input.raml

- Source: http://a.ml/vocabularies/amf/validation#example-validation-error
  Message: should NOT have more than 3 items
  Level: Violation
  Target: file://amf-client/shared/src/test/resources/org/raml/parser/types/builtin/array/input.raml#/declarations/types/array/Colors/example/bad-max
  Property: file://amf-client/shared/src/test/resources/org/raml/parser/types/builtin/array/input.raml#/declarations/types/array/Colors/example/bad-max
  Position: Some(LexicalInformation([(50,15)-(50,39)]))
  Location: file://amf-client/shared/src/test/resources/org/raml/parser/types/builtin/array/input.raml

- Source: http://a.ml/vocabularies/amf/validation#example-validation-error
  Message: should be array
  Level: Violation
  Target: file://amf-client/shared/src/test/resources/org/raml/parser/types/builtin/array/input.raml#/declarations/types/array/Colors/example/bad-type
  Property: file://amf-client/shared/src/test/resources/org/raml/parser/types/builtin/array/input.raml#/declarations/types/array/Colors/example/bad-type
  Position: Some(LexicalInformation([(51,16)-(51,20)]))
  Location: file://amf-client/shared/src/test/resources/org/raml/parser/types/builtin/array/input.raml

- Source: http://a.ml/vocabularies/amf/validation#example-validation-error
  Message: should be array
  Level: Violation
  Target: file://amf-client/shared/src/test/resources/org/raml/parser/types/builtin/array/input.raml#/declarations/types/array/Colors/example/bad-type2
  Property: file://amf-client/shared/src/test/resources/org/raml/parser/types/builtin/array/input.raml#/declarations/types/array/Colors/example/bad-type2
  Position: Some(LexicalInformation([(53,0)-(54,19)]))
  Location: file://amf-client/shared/src/test/resources/org/raml/parser/types/builtin/array/input.raml
```

- 判定: ok
- 备注: 校验输出文本，非代码

---

## B058 · cpp · R4 · tree_sitter_error_ratio

- doc_id: `cpp_00000_007537`
- repo_path: `include/VFSPP/core.hpp`
- 触发详情: `node_ratio=0.0265 byte_ratio=0.4051`

```cpp
#pragma once

#include <string>
#include <vector>

#include <boost/smart_ptr.hpp>
#include <boost/algorithm/string.hpp>

#include "vfspp_compiler_detection.h"
#include "vfspp_export.h"

namespace vfspp
{
	class IFileSystemEntry;

	typedef std::string string_type;

	typedef boost::shared_ptr<IFileSystemEntry> FileEntryPointer;

	const char DirectorySeparatorChar = '/';

	const char * const DirectorySeparatorStr = "/";

	enum EntryType
	{
		UNKNOWN,
		DIRECTORY,
		FILE
	};

	enum Operations
	{
		OP_READ = 1 << 0,
		OP_WRITE = 1 << 1,
		OP_DELETE = 1 << 2,
		OP_CREATE = 1 << 3
	};

	class VFSPP_EXPORT InvalidOperationException : public std::exception
	{
	public:
		InvalidOperationException(const string_type& message = "Invalid operation!") throw() : msg(message)
		{}

		virtual ~InvalidOperationException() throw() {}

		const char* what() const throw() VFSPP_OVERRIDE { return msg.c_str(); }

	private:
		string_type msg;
	};

	class VFSPP_EXPORT FileSystemException : public std::exception
	{
	public:
		FileSystemException(const string_type& message = "Invalid operation!") throw() : msg(message)
		{}

		virtual ~FileSystemException() throw() {}

... (仅显示前 60 行)
```

- 判定: fp
- 备注: 有效 C++ 头文件

---

## B059 · python · R4 · tree_sitter_error_ratio

- doc_id: `python_00000_029260`
- repo_path: `scripts/supervised/exam_real_robot_data/analysis_icm_model_real_bot.py`
- 触发详情: `node_ratio=0.0025 byte_ratio=0.2164`

```python
"""
Since the size of real robot data is huge, we first go though all data then save loss array,
then sort loss array. Finally we use the indexes to find the corresponding graphs
"""
import time
from rllab.core.serializable import Serializable
from numpy.linalg import norm
from numpy import mean
from numpy import std
import numpy as np
import csv, os
import scipy.misc as scm
# import pickle
import tensorflow as tf
from rllab.policies.uniform_control_policy import UniformControlPolicy
from rllab.sampler.utils import rollout
from railrl.policies.cmaes_icm import CMAESPolicy
import argparse
import matplotlib.pyplot as plt
import pickle

OBS_INPUT_SHAPE = [128,128,6]
ACTION_SHAPE = [4]
STATE_SHAPE = [8]

#return img, action, next_img, state, next_state
def load_data(filename):
	obs = []
	next_obs = []
	action = []
	file = open(filename,'rb')
	load_dict = pickle.load(file,encoding='latin1') 
	states = load_dict["states"]
	images = load_dict["images"]
	actions = load_dict["action_list"]
	assert(len(images) == 601)
	assert(len(actions) == 600)
	assert(len(states) == 601)
	return images[:600], actions,images[1:], states[:600], states[1:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('file', type=str,
                        help='path to the data file, should be pickle')
    
    with tf.Session() as sess:
        data = joblib.load(args.file)
        _conv_encoder = data["encoder"]
        _inverse_model = data["inverse_model"]
        _forward_model = data["forward_model"]
        _state_encoder = data["state_encoder"]
        
    s1_ph = tf.placeholder(tf.float32, [None] + OBS_INPUT_SHAPE)/255 - 0.5
	s2_ph = tf.placeholder(tf.float32, [None] + OBS_INPUT_SHAPE)/255 - 0.5
	a_ph = tf.placeholder(tf.float32, [None, 4]) * [1./1023, 1./249, 1./249, 1./1023]
	arm_state1_ph = tf.placeholder(tf.float32, [None, 8]) / 2048
	arm_state2_ph = tf.placeholder(tf.float32, [None, 8]) / 2048
	
	encoder1 = _conv_encoder.get_weight_tied_copy(observation_input=s1_ph)
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 有效实验分析脚本

---

## B060 · cpp · R4 · tree_sitter_error_ratio

- doc_id: `cpp_00000_016482`
- repo_path: `src/standard/bits/DD_IsEnum.hpp`
- 触发详情: `node_ratio=0.0351 byte_ratio=0.2620`

```cpp
//	DDCPP/standard/bits/DD_IsEnum.hpp
#ifndef DD_IS_ENUM_HPP_INCLUDED_
#	define DD_IS_ENUM_HPP_INCLUDED_ 1



#	if __cplusplus < 201103L
#		error ISO/IEC 14882:2011 or a later version support is required for'DD::IsEnum'.



#	endif
#	include <type_traits>

#	include "DD_And.hpp"



DD_DETAIL_BEGIN_
template <typename... ObjectsT_>
struct IsEnum : AndType<IsEnum<ObjectsT_>...> {
};



template <typename ObjectT_>
struct IsEnum<ObjectT_> : StdBoolConstant<std::is_enum<ObjectT_>> {
};



DD_DETAIL_END_



DD_BEGIN_
using detail_::IsEnum;



DD_END_



#endif
```

- 判定: fp
- 备注: 有效 C++ 模板头文件

---

## B061 · javascript · R4 · tree_sitter_error_ratio

- doc_id: `javascript_00000_000887`
- repo_path: `test/api/auth.js`
- 触发详情: `node_ratio=0.0004 byte_ratio=1.0000`

```javascript
'use strict';

/**
 * Log in - call '/api/auth/login' API endpoint
 *
 * @param {object} agent SuperAgent is in the interface so other tests preparing data could provide their agent. Useful when agent holds a state (for ex session).
 * @param {string} email E-mail
 * @param {string} password Password
 * @param {string} expectedHttpCode Expected HTTP code
 *
 * @returns {Promise<Object>} SuperAgent response object
 *
 * @private
 */
const _login = async function (agent, email, password, expectedHttpCode) {
    const path = '/api/auth/login';

    const a = agent
        .post(path)
        .set('Content-Type', 'application/json')
        .send({
            email: email,
            password: password
        })
        .expect(expectedHttpCode)
        .expect('Content-Type', /json/);

    if (expectedHttpCode === 200) {
        a.expect('set-cookie', /.*\.sid=.*; Path=\/api; Expires=.*; HttpOnly/);
    }

    return a;
};

const login = async function (agent, email, password) {
    return _login(agent, email, password, 200);
};

const _loginId = async function (agent, token, clientCert, expectedHttpCode) {
    const path = '/api/auth/id';

    const a = agent
        .post(path)
        .set('Content-Type', 'application/json');

    if (clientCert) {
        a.set('X-SSL-Client-Cert', clientCert);
    }

    if (token) {
        a.send({token: token});
    }

    return a.expect(expectedHttpCode)
        .expect('Content-Type', /json/)
        .then(function (res, err) {
            if (err) return err;
            const data = res.body.data;
            if (data && !data.token && !data.hash) {
                a.expect('set-cookie', /.*\.sid=.*; Path=\/api; Expires=.*; HttpOnly/);
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 有效测试辅助代码，byte_ratio=1.0 属异常

---

## B062 · cpp · R4 · tree_sitter_error_ratio

- doc_id: `cpp_00000_022823`
- repo_path: `src_main/public/zip_utils.cpp`
- 触发详情: `node_ratio=0.0016 byte_ratio=0.0551`

```cpp
// Copyright © 1996-2018, Valve Corporation, All rights reserved.

#include "build/include/build_config.h"

#ifdef OS_WIN
#include "base/include/windows/windows_light.h"
#endif

#include "zip_utils.h"

#include "base/include/base_types.h"
#include "tier0/include/platform.h"
#include "tier1/byteswap.h"
#include "tier1/checksum_crc.h"
#include "tier1/utlbuffer.h"
#include "tier1/utllinkedlist.h"
#include "tier1/utlstring.h"
#include "zip_uncompressed.h"

// Data descriptions for uint8_t swapping - only needed
// for structures that are written to file for use by the game.
BEGIN_BYTESWAP_DATADESC(ZIP_EndOfCentralDirRecord)
  DEFINE_FIELD(signature, FIELD_INTEGER),
      DEFINE_FIELD(numberOfThisDisk, FIELD_SHORT),
      DEFINE_FIELD(numberOfTheDiskWithStartOfCentralDirectory, FIELD_SHORT),
      DEFINE_FIELD(nCentralDirectoryEntries_ThisDisk, FIELD_SHORT),
      DEFINE_FIELD(nCentralDirectoryEntries_Total, FIELD_SHORT),
      DEFINE_FIELD(centralDirectorySize, FIELD_INTEGER),
      DEFINE_FIELD(startOfCentralDirOffset, FIELD_INTEGER),
      DEFINE_FIELD(commentLength, FIELD_SHORT),
END_BYTESWAP_DATADESC()

BEGIN_BYTESWAP_DATADESC(ZIP_FileHeader)
  DEFINE_FIELD(signature, FIELD_INTEGER),
      DEFINE_FIELD(versionMadeBy, FIELD_SHORT),
      DEFINE_FIELD(versionNeededToExtract, FIELD_SHORT),
      DEFINE_FIELD(flags, FIELD_SHORT),
      DEFINE_FIELD(compressionMethod, FIELD_SHORT),
      DEFINE_FIELD(lastModifiedTime, FIELD_SHORT),
      DEFINE_FIELD(lastModifiedDate, FIELD_SHORT),
      DEFINE_FIELD(crc32, FIELD_INTEGER),
      DEFINE_FIELD(compressedSize, FIELD_INTEGER),
      DEFINE_FIELD(uncompressedSize, FIELD_INTEGER),
      DEFINE_FIELD(fileNameLength, FIELD_SHORT),
      DEFINE_FIELD(extraFieldLength, FIELD_SHORT),
      DEFINE_FIELD(fileCommentLength, FIELD_SHORT),
      DEFINE_FIELD(diskNumberStart, FIELD_SHORT),
      DEFINE_FIELD(internalFileAttribs, FIELD_SHORT),
      DEFINE_FIELD(externalFileAttribs, FIELD_INTEGER),
      DEFINE_FIELD(relativeOffsetOfLocalHeader, FIELD_INTEGER),
END_BYTESWAP_DATADESC()
#if !defined(SWDS)

BEGIN_BYTESWAP_DATADESC(ZIP_LocalFileHeader)
  DEFINE_FIELD(signature, FIELD_INTEGER),
      DEFINE_FIELD(versionNeededToExtract, FIELD_SHORT),
      DEFINE_FIELD(flags, FIELD_SHORT),
      DEFINE_FIELD(compressionMethod, FIELD_SHORT),
      DEFINE_FIELD(lastModifiedTime, FIELD_SHORT),
      DEFINE_FIELD(lastModifiedDate, FIELD_SHORT),
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 有效 Valve zip 工具实现

---

## B063 · python · R4 · tree_sitter_error_ratio

- doc_id: `python_00000_034584`
- repo_path: `dogdog045.py`
- 触发详情: `node_ratio=0.0123 byte_ratio=0.1011`

```python
class AImage(AShape):
    color: any

    def __init__(self, width=100, height=None, cx=None, cy=None, image='pet_darui_dog.png'):
        AShape.__init__(self, width, height, cx, cy)
        if image.startswith('http')
            self.pic = Image.open(io.BytesIO(requests.get(image).content))
        else:
            self.pic = Image.open(image)

    def render(self, canvas: ACanvas, frame: int):
        ox, oy, w, h = self.bounds()
        pic = self.pic.resize((int(w), int(h)))
        canvas.image.paste(pic, (int(ox), int(oy)), pic)
```

- 判定: ok
- 备注: 缺冒号等语法错误，片段不完整

---

## B064 · cpp · R4 · tree_sitter_error_ratio

- doc_id: `cpp_00000_005829`
- repo_path: `icing/index/main/posting-list-used_test.cc`
- 触发详情: `node_ratio=0.0071 byte_ratio=0.1419`

```cpp
// Copyright (C) 2019 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "icing/index/main/posting-list-used.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <deque>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "icing/text_classifier/lib3/utils/base/status.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "icing/index/main/posting-list-utils.h"
#include "icing/legacy/index/icing-bit-util.h"
#include "icing/schema/section.h"
#include "icing/store/document-id.h"
#include "icing/testing/common-matchers.h"
#include "icing/testing/hit-test-utils.h"

using std::reverse;
using std::vector;
using testing::ElementsAre;
using testing::ElementsAreArray;
using testing::Eq;
using testing::IsEmpty;
using testing::Le;
using testing::Lt;

namespace icing {
namespace lib {

struct HitElt {
  HitElt() = default;
  explicit HitElt(const Hit &hit_in) : hit(hit_in) {}

  static Hit get_hit(const HitElt &hit_elt) {
    return hit_elt.hit;
  }
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 有效 gtest 用例

---

## B065 · cpp · R4 · tree_sitter_error_ratio

- doc_id: `cpp_00000_007504`
- repo_path: `src/standard/bits/DD_ReferenceCounter.hpp`
- 触发详情: `node_ratio=0.1011 byte_ratio=0.0526`

```cpp
//	DDCPP/standard/bits/DD_ReferenceCounter.hpp
#ifndef DD_REFERENCE_COUNTER_HPP_INCLUDED_
#	define DD_REFERENCE_COUNTER_HPP_INCLUDED_ 1



#	include "DD_global_definitions.hpp"



DD_DETAIL_BEGIN_
struct ReferenceCounter {
	public:
	DD_ALIAS(ThisType, ReferenceCounter);

	public:
	DD_ALIAS(LengthType, ::DD::LengthType);


	public:
	Pair<LengthType> m_reference_count_;


	public:
	Pair<LengthType> const& get_reference_count() const DD_NOEXCEPT {
		return m_reference_count_;
	}


	public:
	LengthType get_strong_reference_count() const DD_NOEXCEPT {
		return get_reference_count().first;
	}


	public:
	LengthType get_weak_reference_count() const DD_NOEXCEPT {
		return get_reference_count().second;
	}


	public:
	ValidityType is_unique_strong_reference() const DD_NOEXCEPT {
		return get_strong_reference_count() == LengthType(1);
	}


	public:
	ValidityType is_unique_weak_reference() const DD_NOEXCEPT {
		return get_weak_reference_count() == LengthType(1);
	}


	public:
	ValidityType has_strong_reference() const DD_NOEXCEPT {
		return get_strong_reference_count();
	}


	public:
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 有效 C++ 引用计数实现

---

## B066 · python · R4 · tree_sitter_error_ratio

- doc_id: `python_00000_012405`
- repo_path: `srcf/database/schema.py`
- 触发详情: `node_ratio=0.0020 byte_ratio=1.0000`

```python
from __future__ import print_function, unicode_literals

from binascii import unhexlify
from enum import Enum
import os
import pwd

import six

from sqlalchemy import Column, Integer, String, Boolean, DateTime, Text, Enum as SQLAEnum, Numeric
from sqlalchemy import event
from sqlalchemy.dialects.postgresql import HSTORE
from sqlalchemy.schema import Table, FetchedValue, CheckConstraint, ForeignKey, DDL
from sqlalchemy.orm import relationship, backref
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.ext.hybrid import hybrid_property
from sqlalchemy.ext.mutable import MutableDict

from .compat import MemberCompat, SocietyCompat, AdminsSetCompat


__all__ = ["Member", "Society", "PendingAdmin",
           "POSTGRES_USER", "RESTRICTED"]


# Should we make the notes & danger flags, and pending-admins
# tables available?

# These postgres roles have special permissions / are mentioned
# in the schema. Everyone else should connect as 'nobody'
schema_users = ("root", "srcf-admin", "hades")

# When connecting over a unix socket, postgres uses `getpeereid`
# for authentication; this is the number that matters:
euid_name = pwd.getpwuid(os.geteuid()).pw_name
if euid_name in schema_users or euid_name.endswith("-adm"):
    POSTGRES_USER = euid_name
else:
    POSTGRES_USER = "nobody"
is_root = POSTGRES_USER == "root" or POSTGRES_USER.endswith("-adm")
is_webapp = POSTGRES_USER == "srcf-admin"
is_hades = POSTGRES_USER == "hades"

RESTRICTED = not is_root


def _hexdump(raw):
    rendered = "".join(chr(x) if len(repr(chr(x))) == 3 else "." for x in range(256))
    safe = []
    for pos in range(0, len(raw), 16):
        line = raw[pos:pos + 16]
        hex_ = " ".join("{:02x}".format(c) for c in line)
        if len(line) > 8:
            hex_ = "{} {}".format(hex_[:24], hex_[24:])
        chars = "".join(rendered[c] if c < len(rendered) else "." for c in line)
        safe.append("{:08x}  {:48s}  |{}|".format(pos, hex_, chars))
    return "\n".join(safe)


CRSID_TYPE = String(7)
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 有效 SQLAlchemy schema

---

## B067 · javascript · R4 · tree_sitter_error_ratio

- doc_id: `javascript_00000_012568`
- repo_path: `data/seeds/01-users.js`
- 触发详情: `node_ratio=0.0289 byte_ratio=1.0000`

```javascript
const bcrypt = require("bcryptjs");

exports.seed = function(knex) {
  // Deletes ALL existing entries
  return knex("user").then(function() {
    // Inserts seed entries
    return knex("user").insert([
      {
        username: "weddingPlaner",
        password: <PASSWORD>.<PASSWORD>Sync("<PASSWORD>"),
        name: "<NAME>",
        phone: 18002341000,
        email: "<EMAIL>",
        location: "Seattle, WA"
      },
      {
        username: "weddingPlaner1",
        password: <PASSWORD>("<PASSWORD>"),
        name: "Sarah",
        phone: 18642341020,
        email: "<EMAIL>",
        location: "Portland"
      },
      {
        username: "weddingPlaner2",
        password: <PASSWORD>("<PASSWORD>"),
        name: "<NAME>",
        phone: 18642341020,
        email: "<EMAIL>",
        location: "NYC"
      }
    ]);
  });
};
```

- 判定: fp
- 备注: 真实 seed 脚本，占位符导致解析失败

---

## B068 · python · R4 · tree_sitter_error_ratio

- doc_id: `python_00000_019806`
- repo_path: `setup.py`
- 触发详情: `node_ratio=0.0474 byte_ratio=0.1759`

```python
try:
    from setuptools import setup
except ImportError:
    from distutils.core import setup

    'description': 'P4rmyKnife - The Swiss Army Knife for P4',
    'author': 'Assembla, Inc.',
    'url': 'https://assembla.com/'
    'author_email': '<EMAIL>',
    'version': '0.1',
    'install_requires': [],
    'packages': ['p4rmyknife'],
    'scripts': [],
    'name': 'p4rmyknife'

setup(name='p4rmyknife',
    description='P4rmyKnife - The Swiss Army Knife for P4',
    author='Assembla, Inc.',
    url='https://assembla.com/'
    author_email='<EMAIL>',
    version='0.1',
    install_requires=[],
    packages=['p4rmyknife'],
    scripts=[]
)
```

- 判定: ok
- 备注: setup.py 语法残缺（孤立字典项、缺逗号）

---

## B069 · python · R4 · tree_sitter_error_ratio

- doc_id: `python_00000_021906`
- repo_path: `tests/pyxl_original/test_eof.py`
- 触发详情: `node_ratio=0.0667 byte_ratio=0.4762`

```python
# coding: mixt
from mixt import html


def test():
    assert str(<Fragment>'''</Fragment>) == """'''"""
```

- 判定: ok
- 备注: mixt 专有语法，仅两行测试，非 Python

---

## B070 · cpp · R4 · tree_sitter_error_ratio

- doc_id: `cpp_00000_006397`
- repo_path: `Source/CoreUtility/Private/CUBlueprintLibrary.cpp`
- 触发详情: `node_ratio=0.0014 byte_ratio=0.4592`

```cpp
// Copyright 2018-current Getnamo. All Rights Reserved


#include "CUBlueprintLibrary.h"
#include "IImageWrapper.h"
#include "IImageWrapperModule.h"
#include "Core/Public/Modules/ModuleManager.h"
#include "Core/Public/Async/Async.h"
#include "Engine/Classes/Engine/Texture2D.h"
#include "Core/Public/HAL/ThreadSafeBool.h"
#include "RHI/Public/RHI.h"
#include "Core/Public/Misc/FileHelper.h"
#include "Engine/Public/OpusAudioInfo.h"
#include "Launch/Resources/Version.h"
#include "Developer/TargetPlatform/Public/Interfaces/IAudioFormat.h"
#include "CoreMinimal.h"
#include "Engine/Engine.h"
#include "CULambdaRunnable.h"
#include "CUOpusCoder.h"
#include "CUMeasureTimer.h"
#include "Hash/CityHash.h"

#pragma warning( push )
#pragma warning( disable : 5046)

//Render thread wrapper struct
struct FUpdateTextureData
{
	UTexture2D* Texture2D;
	FUpdateTextureRegion2D Region;
	uint32 Pitch;
	TArray64<uint8> BufferArray;
	TSharedPtr<IImageWrapper> Wrapper;	//to keep the uncompressed data alive
};

FString UCUBlueprintLibrary::Conv_BytesToString(const TArray<uint8>& InArray)
{
	FString ResultString;
	FFileHelper::BufferToString(ResultString, InArray.GetData(), InArray.Num());
	return ResultString;
}

TArray<uint8> UCUBlueprintLibrary::Conv_StringToBytes(FString InString)
{
	TArray<uint8> ResultBytes;
	ResultBytes.Append((uint8*)TCHAR_TO_UTF8(*InString), InString.Len());
	return ResultBytes;
}

UTexture2D* UCUBlueprintLibrary::Conv_BytesToTexture(const TArray<uint8>& InBytes)
{
	//Convert the UTexture2D back to an image
	UTexture2D* Texture = nullptr;

	IImageWrapperModule& ImageWrapperModule = FModuleManager::LoadModuleChecked<IImageWrapperModule>(FName("ImageWrapper"));
	EImageFormat DetectedFormat = ImageWrapperModule.DetectImageFormat(InBytes.GetData(), InBytes.Num());

	TSharedPtr<IImageWrapper> ImageWrapper = ImageWrapperModule.CreateImageWrapper(DetectedFormat);

	//Set the compressed bytes - we need this information on game thread to be able to determine texture size, otherwise we'll need a complete async callback
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 有效 UE 蓝图库实现

---

## B071 · python · R4 · tree_sitter_error_ratio

- doc_id: `python_00000_015875`
- repo_path: `python/testData/quickdoc/AncestorClassDocstringForConstructor.py`
- 触发详情: `node_ratio=0.0278 byte_ratio=0.1262`

```python
class Base:
    """Class docstring."""

class Sub(Base):
    def __in<the_ref>it__(self):
        pass
```

- 判定: ok
- 备注: 含 <the_ref> 文档标记的片段，非完整代码

---

## B072 · python · R4 · tree_sitter_error_ratio

- doc_id: `python_00000_008615`
- repo_path: `{{cookiecutter.project_name}}/{{cookiecutter.app_name}}/extensions.py`
- 触发详情: `node_ratio=0.0714 byte_ratio=0.6076`

```python
from flask_marshmallow import Marshmallow{% if cookiecutter.use_celery == 'yes'%}
from celery import Celery

celery = Celery(){% endif %}
ma = Marshmallow()

```

- 判定: ok
- 备注: cookiecutter jinja 模板，非有效 Python

---

## B073 · cpp · R4 · tree_sitter_error_ratio

- doc_id: `cpp_00000_009310`
- repo_path: `emu-ex-plus-alpha/imagine/src/base/iphone/ICadeHelper.hh`
- 触发详情: `node_ratio=0.0513 byte_ratio=0.2799`

```cpp
#pragma once

#include <input/Input.hh>
#include <input/common/iCade.hh>

struct ICadeHelper
{
	UIView *mainView, *dummyInputView;
	uint active, cycleResponder;

	void init(UIView *mainView)
	{
		if(!dummyInputView)
		{
			logMsg("init iCade helper");
			dummyInputView = [[UIView alloc] initWithFrame:CGRectZero];
			var_selfs(mainView);
			if(active)
			{
				[mainView becomeFirstResponder];
			}
		}
	}

	void setActive(uint active)
	{
		var_selfs(active);
		logMsg("set iCade active %d", active);
		if(!mainView)
			return;
		if(active)
		{
			[mainView becomeFirstResponder];
		}
		else
		{
			[mainView resignFirstResponder];
		}
	}

	uint isActive()
	{
		return active;
	}

	void didEnterBackground()
	{
		if(active)
			[mainView resignFirstResponder];
	}

	void didBecomeActive()
	{
		if(active)
			[mainView becomeFirstResponder];
	}

	void insertText(NSString *text)
	{
		using namespace Input;
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 有效 Objective-C++ 实现

---

## B074 · javascript · R4 · tree_sitter_error_ratio

- doc_id: `javascript_00000_004306`
- repo_path: `MadWare.Hathor.FrontEnd/src/js/components/shared/Playlist.js`
- 触发详情: `node_ratio=0.0467 byte_ratio=1.0000`

```javascript
import React from 'react'

import { canPlayVideo, isPlaylistEmpty, videoPropType } from './../../utils/playlist';
import { createSignature } from './../../utils/utils';

class Playlist extends React.Component {

  onRemoveVideo(videoId) {
    this.props.onPlaylistRemoveVideo(videoId);
  }

  onUpVoteVideo(videoId) {
    this.props.onPlaylistUpVoteVideo(videoId);
  }

  render() {
    return (
      <div class="row">
        <div class="col-md-12">

          <div class="bs-component">
            <div class="jumbotron">

              <div class="bs-component">
                <div class="list-group">

                  {!this.props.serverExists ?
                    (<p>Playlist with this id does not exist or was closed!</p>) : null}

                  {isPlaylistEmpty(this.props.serverExists, this.props.videos.length) ?
                    (<p>Playlist is currently empty!</p>) : null}

                  {this.props.videos.map( function(v,i) {
                    let sig = createSignature( this.props.serverId+this.props.clientId, v.id );
                    return (
                      <div key={v.id} class={"list-group-item" + (v.id === this.props.currentVideoId ? " playing" : "")}>
                        <div class="row-picture">
                          <img class="circle" src={v.thumbnail} alt="icon"/>
                        </div>
                        <div class="row-content">
                          <p class="list-group-item-text">{v.title}</p>

                          {sig !== v.secretId && !v.upVotes.find( vote => vote == sig ) ?
                            (<span class="upvotes">{v.upVotes.length}
                             <i style={{cursor: "pointer"}} class="material-icons" onClick={this.onUpVoteVideo.bind(this, v.id)}>favorite</i>
                            </span>) :
                            (<span class="upvotes">{v.upVotes.length}
                             <i class="material-icons">grade</i>
                            </span>)}

                          { v.id !== this.props.currentVideoId && (sig === v.secretId || this.props.isServer) ?
                            (<i style={{cursor: "pointer"}} class="material-icons" onClick={this.onRemoveVideo.bind(this, v.id)}>clear</i>) : null}

                          {v.wasPlayed ?
                            (<i style={{float: "right"}} class="material-icons">check box</i>) : null}

                        </div>
                      </div>
                    );

... (仅显示前 60 行)
```

- 判定: fp
- 备注: 有效 React 组件

---

## B075 · javascript · R4 · tree_sitter_error_ratio

- doc_id: `javascript_00000_026297`
- repo_path: `api/controllers/UserController.js`
- 触发详情: `node_ratio=0.0111 byte_ratio=1.0000`

```javascript
'use strict';

var mongoose = require('mongoose'),
    User = mongoose.model('Users'),
    Session = mongoose.model('Sessions'),
    sha512 = require('js-sha512').sha512,
    fs = require('fs'),
    env = JSON.parse(fs.readFileSync('./api/security/static/env.json', 'utf8')),
    log = require('node-pretty-log');

exports.create_a_user = (req, res) => {

    log('info', 'creating a user');
    var new_user = new User(req.body);
    new_user.password = <PASSWORD>(<PASSWORD>user.password);
    new_user.save((err, user) => {
        if (err) {
            if (err.code === 11000) { // duplicate email
                log('warn', 'Oops, something going wrong', { task: 'Creating a user' }, 'caused by: Insert Duplicate email');
            } else {
                log('warn', 'Oops, something going wrong', { task: 'Creating a user' });
            }
            res.send(err);
        } else {
            log('success', 'A user was created as planned');
            res.json({
                message: 'User successfully created',
                userId: user._id
            });
        }
    });

};

exports.delete_a_user = (req, res) => {

    log('info', 'Deleting a user');
    User.remove({
        email: req.body.username,
        password: <PASSWORD>(req.body.password)
    }, (err, user) => {
        if (err) {
            log('warn', 'Oops, something going wrong', { task: 'Deleting a user' });
            res.send(err);
        } else {
            log('success', 'A user was deleted as planned');
            res.json({ message: 'User successfully deleted' });
        }
    });

};

exports.get_a_user = (req, res) => {

    log('info', 'Getting a user');
    User.findById(req.params.userId, (err, user) => {
        if (err) {
            log('warn', 'Oops, something going wrong', { task: 'Getting a user' });
            res.send(err);
        } else {
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 有效 Express 控制器

---

## B076 · python · R4 · tree_sitter_error_ratio

- doc_id: `python_00000_023975`
- repo_path: `convert-to-loom/convert-to-loom-3.py`
- 触发详情: `node_ratio=0.0340 byte_ratio=0.1122`

```python
#!/bin/python3
import sys
import os
import pandas as pd
import scanpy as sc
import anndata
from anndata import AnnData

sc.settings.verbosity = 3  # verbosity: errors (0), warnings (1), info (2), hints (3)

working_dir = os.getcwd()

adata = sc.read(os.path.join(working_dir, 'gene_count.txt'),
                cache=True,
                delimiter=' ').transpose()
print('adata variables:')
print(dir(adata))
df_cell = pd.read_csv(os.path.join(working_dir, 'cell_annotate.csv'), delimiter=',')
df_gene = pd.read_csv(os.path.join(working_dir, 'gene_annotate.csv'), delimiter=',')
df_cell.index = df_cell["sample"]
df_gene.index = df_gene["gene_id"]
adata.obs = df_cell # based off of index
adata.var = df_gene
# save the loom file
adata.write_loom("output.loom")


# gene count - cell by gene, based on index. They're exported using the same index
# annotations on the columns
# gene index annotations on the rows
# other thing to look at - anndata. CDS objects (cell dataset, in R)
# h5ad, loom, cds, and Seurat. And now our pubweb format.


top row - dimensions of the dataset. It's a sparse matrix.
It's mostly zeroes. 
58 - 1 1 -> 
# matrix market format, https://math.nist.gov/MatrixMarket/formats.html
First column is row, second column is column, the third is value. Index is 1 based
# wilfred is struggling to convert this to a dense matrix. -> they're straight up data tables.

HDF5 -either sparse matrices or strongly typed big-ass lists. 



```

- 判定: fp
- 备注: 有效 scanpy 转换脚本

---

## B077 · python · R4 · tree_sitter_error_ratio

- doc_id: `python_00000_000540`
- repo_path: `apps/interactor/tests/commander/commands/test_animations.py`
- 触发详情: `node_ratio=0.0032 byte_ratio=1.0000`

```python
# coding: spec

from interactor.commander.store import store, load_commands

from photons_app.mimic.event import Events
from photons_app import helpers as hp

from photons_canvas.points.simple_messages import Set64

from unittest import mock
import pytest


@pytest.fixture()
def store_clone():
    load_commands()
    return store.clone()


@pytest.fixture()
def final_future():
    fut = hp.create_future()
    try:
        yield fut
    finally:
        fut.cancel()


@pytest.fixture()
async def sender(devices, final_future):
    async with devices.for_test(final_future) as sender:
        yield sender


@pytest.fixture()
async def make_server(store_clone, server_wrapper, FakeTime, MockedCallLater, sender, final_future):
    with FakeTime() as t:
        async with MockedCallLater(t) as m:
            async with server_wrapper(store_clone, sender, final_future) as server:
                yield server, m


@pytest.fixture()
def server(make_server):
    return make_server[0]


@pytest.fixture()
def m(make_server):
    return make_server[1]


@pytest.fixture(autouse=True)
def set_async_timeout(request):
    request.applymarker(pytest.mark.async_timeout(15))


describe "Animation Commands":

    async it "can get info and help", server, m:
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 有效 pytest 用例与 fixture，ratio 异常

---

## B078 · javascript · R4 · tree_sitter_error_ratio

- doc_id: `javascript_00000_010907`
- repo_path: `tests/baselines/reference/varArgsOnConstructorTypes.js`
- 触发详情: `node_ratio=0.0325 byte_ratio=0.0863`

```javascript
//// [varArgsOnConstructorTypes.ts]
export class A {
    constructor(ctor) { }
}

export class B extends A {
    private p1: number;
    private p2: string;

    constructor(element: any, url: string) {
       super(element);
        this.p1 = element;
        this.p2 = url;
    }
}

export interface I1 {
    register(inputClass: new(...params: any[]) => A);
    register(inputClass: { new (...params: any[]): A; }[]);
}


var reg: I1;
reg.register(B);


//// [varArgsOnConstructorTypes.js]
var __extends = (this && this.__extends) || function (d, b) {
    for (var p in b) if (b.hasOwnProperty(p)) d[p] = b[p];
    function __() { this.constructor = d; }
    d.prototype = b === null ? Object.create(b) : (__.prototype = b.prototype, new __());
};
define(["require", "exports"], function (require, exports) {
    "use strict";
    var A = (function () {
        function A(ctor) {
        }
        return A;
    }());
    exports.A = A;
    var B = (function (_super) {
        __extends(B, _super);
        function B(element, url) {
            _super.call(this, element);
            this.p1 = element;
            this.p2 = url;
        }
        return B;
    }(A));
    exports.B = B;
    var reg;
    reg.register(B);
});
```

- 判定: ok
- 备注: TS 基线快照（编译前后对照），非可执行代码

---

## B079 · cpp · R4 · tree_sitter_error_ratio

- doc_id: `cpp_00000_029803`
- repo_path: `X-CUBE-AI.7.0.0/Middlewares/ST/AI/TFliteMicro/Src/tflm_c.cc`
- 触发详情: `node_ratio=0.0041 byte_ratio=0.8544`

```cpp
/**
 ******************************************************************************
 * @file    tflm_c.cc
 * @author  AIS Team
 * @brief   Light C-wrapper for TFLight micro runtime
 ******************************************************************************
 * @attention
 *
 * <h2><center>&copy; Copyright (c) 2021 STMicroelectronics.
 * All rights reserved.</center></h2>
 *
 * This software component is licensed by ST under BSD 3-Clause license,
 * the "License"; You may not use this file except in compliance with the
 * License. You may obtain a copy of the License at:
 *                        opensource.org/licenses/BSD-3-Clause
 *
 ******************************************************************************
 */

/*
 * see header file
 *
 * Notes: (implementation consideration)
 * - when an instance of the interpreter is created, a context object (~1248 Bytes)
 *   is created, dynamically allocated (see tflm_c_create() fct).
 *   This allocation is done, through the new C++ operator. To be able to
 *   monitor the usage of the heap, new operator is expected to be
 *   based on the C-malloc/free functions.
 * - Default SimpleAllocator has been extended to avoid the memory leak. In the
 *   'EndEvent()' function, tensor object ('ctx_->interpreter.tensor(ts_idx)')
 *   is created as a persistent object (default behavior). This derived allocator
 *   allows to have the scoped allocations in the Temporary Section.
 */

#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/kernels/micro_ops.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/version.h"
#include "tensorflow/lite/micro/micro_allocator.h"
#include "tensorflow/lite/micro/micro_profiler.h"
#include "tensorflow/lite/micro/simple_memory_allocator.h"
#include "tensorflow/lite/micro//memory_helpers.h"

#include "tflm_c.h"

// enable (=1) the capability to manage multiple output tensors in observer CB
//  else only the first output tensor will be provided.
#define _MULTIPLE_NODE_OUTPUTS_SUPPORT (1)

// if (=0), resolver is created with all built-in operators
#if !defined(TFLM_RUNTIME_USE_ALL_OPERATORS)
#define TFLM_RUNTIME_USE_ALL_OPERATORS 1
#endif

// if enabled indicates the maximum number of output tensors
#if defined(_MULTIPLE_NODE_OUTPUTS_SUPPORT) and _MULTIPLE_NODE_OUTPUTS_SUPPORT == 1
#define _MAX_NODE_OUTPUTS_SUPPORT (10)
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 有效 TFLite Micro C 封装

---

## B080 · javascript · R4 · tree_sitter_error_ratio

- doc_id: `javascript_00000_021205`
- repo_path: `app/containers/SidebarContainer.js`
- 触发详情: `node_ratio=0.0449 byte_ratio=0.9402`

```javascript

// @flow
import type { Node } from 'react';
import React, { Component } from 'react';
import { observer } from 'mobx-react';
import { computed } from 'mobx';
import Sidebar from '../components/topbar/Sidebar';
import type { InjectedOrGenerated } from '../types/injectedPropsType';
import { allCategories } from '../stores/stateless/sidebarCategories';
import { PublicDeriver } from '../api/ada/lib/storage/models/PublicDeriver';

export type GeneratedData = typeof SidebarContainer.prototype.generated;

@observer
export default class SidebarContainer extends Component<InjectedOrGenerated<GeneratedData>> {

  toggleSidebar: void => Promise<void> = async () => {
    await this.generated.actions.profile.toggleSidebar.trigger();
  }

  render(): Node {
    const { stores } = this.generated;
    const { profile } = stores;

    return (
      <Sidebar
        onCategoryClicked={category => {
          this.generated.actions.router.goToRoute.trigger({
            route: category.route,
          });
        }}
        isActiveCategory={
          category => this.generated.stores.app.currentRoute.startsWith(category.route)
        }
        categories={allCategories.filter(category => category.isVisible({
          hasAnyWallets: this.generated.stores.wallets.hasAnyWallets,
          selected: this.generated.stores.wallets.selected,
          currentRoute: this.generated.stores.app.currentRoute,
        }))}
        onToggleSidebar={this.toggleSidebar}
        isSidebarExpanded={profile.isSidebarExpanded}
      />
    );
  }

  @computed get generated(): {|
    actions: {|
      profile: {|
        toggleSidebar: {|
          trigger: (params: void) => Promise<void>
        |}
      |},
      router: {|
        goToRoute: {|
          trigger: (params: {|
            publicDeriver?: null | PublicDeriver<>,
            params?: ?any,
            route: string
          |}) => void
        |}
... (仅显示前 60 行)
```

- 判定: fp
- 备注: 有效 Flow 容器组件

---


> （注：部分内容由豆包 AI 生成）