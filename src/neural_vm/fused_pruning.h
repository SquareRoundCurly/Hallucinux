// Specialize an affine/ReLU graph on a constant input coordinate. This is
// independent of the meaning of that coordinate. All terms retain their
// original FP64 scatter order. No tolerance, sparsity threshold or guest
// operation list is involved.
struct Region {
    double key;
    vector<int> offsets, indices;
    vector<double> weights, bias;
    struct Projection { int start, length, source; };
    vector<Projection> projections;
    bool inactive=false, valid=true;

    Region(const Graph& g, const uint8_t* binary, int axis, double value,
           bool specialize, const vector<int>& gates) : key(value) {
        struct Range { double low, high; };
        vector<Range> bounds(g.inputs + g.nodes);
        for (int i=0; i<g.inputs; ++i)
            bounds[i] = {0, binary[i] ? 1. : checks::scalar_limit};
        bounds[axis] = {key, key};
        // The caller verifies the running-status input before each use.
        if (specialize) bounds[3] = {0,0};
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
            if (!std::isfinite(lo) || !std::isfinite(hi)) {
                valid=false;
                return;
            }
            if (binary[g.inputs+i]) hi = std::min(1., hi);
            bounds[g.inputs+i] = {positive(lo), positive(hi)};
        }

        // A request with every consuming gate proven zero has no live
        // payload. The memory module still supplies its page count.
        if (!gates.empty()) {
            inactive=true;
            for (int gate : gates) {
                int i=g.nodes+gate;
                for (int j=g.offsets[i]; j<g.offsets[i+1]; ++j)
                    if (bounds[g.indices[j]].high!=0) inactive=false;
            }
            if (inactive) return;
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
        // A region may turn a previously unproved scalar mux into an
        // identity on a bit. Track that proof at the surviving tape slot.
        vector<uint8_t> bit_slot(binary,binary+g.inputs);
        for (int k=0; k<g.inputs; ++k) slot[k]=k;
        offsets.push_back(0);
        for (int i=0; i<g.nodes+g.outputs; ++i) {
            int k=g.inputs+i;
            if (i<g.nodes && !live[k]) continue;
            int first=indices.size();
            bool constant=i<g.nodes && bounds[k].low==bounds[k].high;
            if (specialize && !constant && i<g.nodes) {
                // A row with one variable binary input can be certified as
                // an identity by evaluating both possible activations in
                // original order. No reassociation of constant terms.
                double zero=g.bias[i], one=zero;
                int bit=-1;
                for (int j=g.offsets[i]; j<g.offsets[i+1]; ++j) {
                    int src=g.indices[j];
                    auto b=bounds[src];
                    if (b.low!=b.high) {
                        if (!bit_slot[slot[src]] || (bit!=-1 && bit!=slot[src])) {
                            bit=-1;
                            break;
                        }
                        bit=slot[src];
                        b={0,1};
                    }
                    zero+=g.weights[j]*b.low;
                    one+=g.weights[j]*b.high;
                }
                if (bit>=0 && positive(zero)==0 && positive(one)==1) {
                    slot[k]=bit;
                    continue;
                }
            }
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
                bit_slot.push_back(binary[k]);
                bias.push_back(constant ? bounds[k].low : g.bias[i]);
            }
            offsets.push_back(indices.size());
        }
        if (specialize) {
            // Group contiguous identity readouts and exact zeros. Other
            // readouts retain the reference implementation's sparse sum.
            int n=bias.size();
            for (int i=0; i<g.outputs; ++i) {
                int a=offsets[n+i], b=offsets[n+i+1];
                int src=a==b ? -1 : (b==a+1 && weights[a]==1 ? indices[a] : -2);
                if (!projections.empty()) {
                    auto& p=projections.back();
                    if ((p.source<0 && src==p.source) ||
                        (p.source>=0 && src==p.source+p.length)) {
                        ++p.length;
                        continue;
                    }
                }
                projections.push_back({i,1,src});
            }
        }
    }

    void eval(const Graph& original, const double* x, double* y, double* tape) const {
        if (inactive) {
            fill_n(y, original.outputs, 0.);
            return;
        }
        int n=bias.size();
        Graph smaller{original.inputs, n, projections.empty() ? original.outputs : 0, offsets.data(),
                      indices.data(), weights.data(), bias.data()};
        smaller.eval(x, y, tape);
        for (auto p : projections) {
            if (p.source>=0) {
                // Preserve the readout's initial +0 for signed-zero inputs.
                for (int j=0; j<p.length; ++j) y[p.start+j]=0.+tape[p.source+j];
            }
            else if (p.source==-1) fill_n(y+p.start,p.length,0.);
            else for (int i=p.start; i<p.start+p.length; ++i) {
                double sum=0;
                for (int j=offsets[n+i]; j<offsets[n+i+1]; ++j)
                    sum+=tape[indices[j]]*weights[j];
                y[i]=sum;
            }
        }
    }
};

// The projection is the same scalar embedding used by the expert banks. Use
// the same exact one-hot ReLU gates to memoize reduced graphs for it. No model
// parameter depends on this cache. Regions contain only immutable coefficients.
struct ConditionalGraph {
    const Graph& graph;
    const uint8_t* binary;
    vector<Region> regions;
    int axis;
    bool specialize;
    vector<int> gates;
    uint16_t recent[256]={};

    struct Span { int first, count; bool bits; };
    vector<Span> spans;

    ConditionalGraph(const Graph& g, int coordinate, const uint8_t* proof,
                     bool specialized, vector<int> gate_outputs={}) :
        graph(g), binary(proof), axis(coordinate), specialize(specialized),
        gates(std::move(gate_outputs)) {
        for (int i=0; i<g.inputs;) {
            int first=i++;
            while (i<g.inputs && binary[i]==binary[first]) ++i;
            spans.push_back({first,i-first,bool(binary[first])});
        }
    }

    bool in_domain(const double* x) const {
        for (auto span : spans) {
            const auto* start=x+span.first;
            if (span.bits ? !checks::valid<checks::Domain::binary>(start,span.count)
                          : !checks::valid<checks::Domain::nonnegative>(start,span.count))
                return false;
        }
        return true;
    }

    void eval(const double* x, double* y, double* tape) {
        if ((!specialize || x[3]==0) && in_domain(x)) {
            const double feature=x[axis];
            auto& hit=recent[std::hash<double>{}(feature)%256];
            if (hit && regions[hit-1].key==feature)
                return regions[hit-1].eval(graph,x,y,tape);
            for (size_t i=0; i<regions.size(); ++i) {
                const auto& region=regions[i];
                double d=feature-region.key;
                if (positive(1 - positive(d) - positive(-d))==1 && d==0) {
                    hit=i+1;
                    return region.eval(graph,x,y,tape);
                }
            }
            if (regions.size()<256) {
                regions.emplace_back(graph,binary,axis,feature,specialize,gates);
                if (!regions.back().valid) {
                    // A bound may overflow even when the actual activation
                    // is finite. No proof is available for this region.
                    regions.pop_back();
                    return graph.eval(x,y,tape);
                }
                hit=regions.size();
                return regions.back().eval(graph,x,y,tape);
            }
        }
        // Outside the optimization domain, evaluate the full weight graph.
        graph.eval(x,y,tape);
    }
};
