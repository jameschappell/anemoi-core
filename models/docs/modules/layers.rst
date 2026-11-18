########
 Layers
########

***********************
 Environment Variables
***********************

``ANEMOI_INFERENCE_NUM_CHUNKS``
===============================

This environment variable controls the number of chunks used in the
`Mapper` and `Processor` during inference. Setting this variable allows
the model to split large computations into a specified number of smaller
chunks, reducing memory overhead. If not set, it falls back to the
default value of, 1 i.e. no chunking. See pull request `#46
<https://github.com/ecmwf/anemoi-models/pull/46>`_. For finer control,
set the following environment variables:

``ANEMOI_INFERENCE_NUM_CHUNKS_MAPPER``
======================================

This environment variable controls the number of chunks used in the
`Mapper` during inference.

``ANEMOI_INFERENCE_NUM_CHUNKS_PROCESSOR``
=========================================

This environment variable controls the number of chunks used in the
`Processor` during inference.

*********
 Mappers
*********

.. automodule:: anemoi.models.layers.mapper
   :members:
   :no-undoc-members:
   :show-inheritance:

************
 Processors
************

.. automodule:: anemoi.models.layers.processor
   :members:
   :no-undoc-members:
   :show-inheritance:

********
 Chunks
********

.. automodule:: anemoi.models.layers.chunk
   :members:
   :no-undoc-members:
   :show-inheritance:

********
 Blocks
********

.. automodule:: anemoi.models.layers.block
   :members:
   :no-undoc-members:
   :show-inheritance:

*******
 Graph
*******

.. automodule:: anemoi.models.layers.graph
   :members:
   :no-undoc-members:
   :show-inheritance:

*****************
 Graph Providers
*****************

.. automodule:: anemoi.models.layers.graph_provider
   :members:
   :no-undoc-members:
   :show-inheritance:

******
 Conv
******

.. automodule:: anemoi.models.layers.conv
   :members:
   :no-undoc-members:
   :show-inheritance:

***********
 Attention
***********

.. automodule:: anemoi.models.layers.attention
   :members:
   :no-undoc-members:
   :show-inheritance:

************************
 Multi-Layer Perceptron
************************

.. automodule:: anemoi.models.layers.mlp
   :members:
   :no-undoc-members:
   :show-inheritance:

********************
 Spherical wavelets
********************

``ComplexDirectionalSphericalWaveletTransform`` analyses complete native Gaussian-grid fields
into scalar/spin directional channels and a complementary low-pass map.
It shares the S2LET windows and spectral operators with the Riesz structure
tensor. The directional loss functions are provided by anemoi-training.

On the retained band-limited subspace, the complete scalar/spin analysis is
a tight frame: its quadrature-weighted adjoint provides synthesis, with a
``2*pi`` weight for the directional channels. Round-trip and energy tests
include both channels, multiple low-pass cutoffs, and native octahedral and
N320 grids. Reconstruction is limited to the retained harmonics and is
subject to quadrature and floating-point error. Because the frame is tight,
the adjoint is also the pseudo-inverse (canonical dual frame) of the analysis.
The oriented response ``U + exp(2i*gamma) * V`` vanishes for ``gamma`` along
the local gradient and peaks along the crests, where ``gamma`` is measured from
south towards east.

Use ``channels, lowpass = transform(fields)`` followed by
``reconstructed = transform.synthesis(channels, lowpass)``. Synthesis uses
both scalar and spin channels, is differentiable, and works without an
autograd pass during evaluation. Its ``inverse`` attribute remains the
inverse spherical-harmonic transform, not the wavelet-synthesis method.

For a standalone synthesis module, use ``InverseComplexDirectionalSphericalWaveletTransform``
with the same geometry, truncation and ``J_min`` as the analysis module.
It owns its operators and delegates to the same synthesis implementation:

.. code-block:: python

   from anemoi.models.layers.spherical_wavelets import ComplexDirectionalSphericalWaveletTransform
   from anemoi.models.layers.spherical_wavelets import InverseComplexDirectionalSphericalWaveletTransform

   analysis = ComplexDirectionalSphericalWaveletTransform(nlat=32, truncation=15, J_min=1)
   synthesis = InverseComplexDirectionalSphericalWaveletTransform(nlat=32, truncation=15, J_min=1)
   channels, lowpass = analysis(fields)
   reconstructed = synthesis(channels, lowpass)

For arbitrary grid fields, analysis followed by synthesis is a projection P
onto the retained harmonics: ``P(P(fields))`` equals ``P(fields)`` up to
numerical error. For arbitrary coefficient arrays, synthesis followed by
analysis projects onto the consistent coefficient space rather than
reproducing coefficient components outside the analysis range.

.. automodule:: anemoi.models.layers.spherical_wavelets
   :members: ComplexDirectionalSphericalWaveletTransform, InverseComplexDirectionalSphericalWaveletTransform, SphericalGradient, RieszStructureTensor
   :no-undoc-members:
   :show-inheritance:

*******
 Utils
*******

.. automodule:: anemoi.models.layers.utils
   :members:
   :no-undoc-members:
   :show-inheritance:
