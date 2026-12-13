// Specialize an affine/ReLU graph on a constant input coordinate. This is
// independent of the meaning of that coordinate. All terms retain their
// original FP64 scatter order. No tolerance, sparsity threshold or guest
// operation list is involved.
struct Region {
    double key;
    vector<int> offsets, indices;
    vector<double> weights, bias;

    Region(const Graph& g, const uint8_t* binary, int axis, double value) : key(value) {
        struct Range { double low, high; };
        vector<Range> bounds(g.inputs + g.nodes);
        for (int i=0; i<g.inputs; ++i) bounds[i] = {0, binary[i] ? 1. : 8589934592.};
        bounds[axis] = {key, key};
        // Affine interval evaluation with sign-aware endpoints and the exact
        // order of operations of Graph::eval (FMA contraction disabled).
        for (int i=0; i<g.nodes; ++i) {
            double lo=g.bias[i], hi=lo;
            for (int j=g.offsets[i]; j<g.offsets[i+1]; ++j) {
                const auto& src=bounds[g.indices[j]];
                const double w=g.weights[j];
                lo += w * (w > 0 ? src.low : src.high);
                hi += w * (w > 0 ? src.high : src.low);
            }
            if (!std::isfinite(lo) || !std::isfinite(hi))
                throw std::overflow_error("nonfinite activation bounds");
            if (binary[g.inputs+i]) hi = std::min(1., hi);
            bounds[g.inputs+i] = {positive(lo), positive(hi)};
        }

        // Walk backwards from all readouts. A constant hidden node has no
        // dependencies. A proven zero needs no outgoing edges either.
        vector<char> live(g.inputs + g.nodes, 0);
        for (int i=g.nodes+g.outputs-1; i>=0; --i) {
            if (i<g.nodes) {
                const auto& b=bounds[g.inputs+i];
                if (!live[g.inputs+i] || b.low==b.high) continue;
            }
            for (int j=g.offsets[i]; j<g.offsets[i+1]; ++j) {
                int k=g.indices[j];
                if (bounds[k].high!=0) live[k]=1;
            }
        }

        vector<int> slot(g.inputs+g.nodes);
        for (int k=0; k<g.inputs; ++k) slot[k]=k;
        offsets.push_back(0);
        for (int i=0; i<g.nodes+g.outputs; ++i) {
            int k=g.inputs+i;
            if (i<g.nodes && !live[k]) continue;
            int first=indices.size();
            bool constant=i<g.nodes && bounds[k].low==bounds[k].high;
            if (!constant) {
                for (int j=g.offsets[i]; j<g.offsets[i+1]; ++j) {
                    int src=g.indices[j];
                    if (bounds[src].high==0) continue;
                    indices.push_back(slot[src]);
                    weights.push_back(g.weights[j]);
                }
            }
            if (i<g.nodes) {
                // All inputs and hidden outputs are nonnegative.
                if (indices.size()==size_t(first+1) && weights.back()==1 && g.bias[i]==0) {
                    slot[k]=indices.back();
                    indices.pop_back();
                    weights.pop_back();
                    continue;
                }
                slot[k]=g.inputs+bias.size();
                bias.push_back(constant ? bounds[k].low : g.bias[i]);
            }
            offsets.push_back(indices.size());
        }
    }

    void eval(const Graph& original, const double* x, double* y, double* tape) const {
        Graph smaller{original.inputs, int(bias.size()), original.outputs, offsets.data(),
                      indices.data(), weights.data(), bias.data()};
        smaller.eval(x, y, tape);
    }
};

// The projection is the same scalar embedding used by the expert banks. Use
// the same exact one-hot ReLU gates to memoize reduced graphs for it. No model
// parameter depends on this cache. It lives for one call to neural_run.
struct ConditionalGraph {
    const Graph& graph;
    const uint8_t* binary;
    vector<Region> regions;
    int axis;

    ConditionalGraph(const Graph& g, int coordinate, const uint8_t* proof) :
        graph(g), binary(proof), axis(coordinate) {}

    void eval(const double* x, double* y, double* tape) {
        bool bounded=true;
        for (int i=0; i<graph.inputs; ++i)
            bounded &= binary[i] ? (x[i]==0) | (x[i]==1) : (x[i]>=0) & (x[i]<=8589934592.);
        if (bounded) {
            const double feature=x[axis];
            for (const auto& region : regions) {
                double d=feature-region.key;
                if (positive(1 - positive(d) - positive(-d))==1 && d==0)
                    return region.eval(graph,x,y,tape);
            }
            if (regions.size()<256) {
                try {
                    regions.emplace_back(graph,binary,axis,feature);
                } catch (const std::overflow_error&) {
                    // A bound may overflow even when the actual activation
                    // is finite. No proof is available for this region.
                    return graph.eval(x,y,tape);
                }
                return regions.back().eval(graph,x,y,tape);
            }
        }
        // Outside the optimization domain, evaluate the full weight graph.
        graph.eval(x,y,tape);
    }
};
