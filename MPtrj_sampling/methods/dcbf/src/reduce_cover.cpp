// Lossless presolve for unit-cost set cover. All original frame and state IDs retained.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <stdexcept>
#include <numeric>
using namespace std;
using Rows=vector<vector<int>>;
template<class T> vector<T> read_file(const string& name){
    ifstream f(name,ios::binary|ios::ate);
    if(!f || f.tellg()%sizeof(T)) throw runtime_error("bad input "+name);
    vector<T> a(size_t(f.tellg())/sizeof(T)); f.seekg(0);
    if(!f.read((char*)a.data(),a.size()*sizeof(T))) throw runtime_error("incomplete "+name);
    return a;
}
template<class T> void write_file(const string& name,const vector<T>& a){
    ofstream f(name,ios::binary);
    if(!f.write((char*)a.data(),a.size()*sizeof(T))) throw runtime_error("write failed "+name);
}
struct Edge{int f,r;};
#ifndef COVER_UTILITIES_ONLY
int main(int argc,char** argv){
    if(argc!=3) throw runtime_error("Usage: reduce_cover work/mp E|F");
    string ds=argv[1],arm=argv[2],p=ds+"_"+arm;
    auto edges=read_file<Edge>(p+"_pairs.bin");
    auto dist=read_file<double>(ds+"_dist.bin");
    int n=dist.size(),m=0;
    for(auto e:edges)m=max(m,e.r+1);
    vector<char> prefer(n);
    for(int v:read_file<int>(ds+(arm=="E"?"_C.bin":"_A.bin")))prefer.at(v)=1;
    auto cheaper=[&](int a,int b){
        if(prefer[a]!=prefer[b])return prefer[a]>prefer[b];
        if(arm=="E" && dist[a]!=dist[b])return dist[a]<dist[b];
        return a<b;
    };
    vector<int> chosen;
    // Remove one-sided dominance only; keep one deterministic representative of equal sets.
    Rows rows(m),cols(n);
    for(int pass=0;!edges.empty() && pass<60;pass++){
        for(auto& v:cols)v.clear();
        for(auto& v:rows)v.clear();
        for(auto e:edges){cols[e.f].push_back(e.r); rows[e.r].push_back(e.f);}
        vector<char> fr(n),rr(m);
        int force=0,cd=0,rd=0;
        for(auto& r:rows)if(r.size()==1 && !fr[r[0]]){
            int f=r[0];chosen.push_back(f); fr[f]=1;force++;
            for(int j:cols[f])rr[j]=1;
        }
        if(!force){
            for(auto& r:rows)if(r.size()>1)sort(r.begin(),r.end());
            for(auto& c:cols)if(c.size()>1)sort(c.begin(),c.end());
            // A frame whose remaining states are a subset of another frame can be replaced.
            vector<int> single(m,-1);
            for(int f=0;f<n;f++)if(cols[f].size()==1){
                int j=cols[f][0],g=single[j];
                if(g==-1 || cheaper(f,g))single[j]=f;
            }
            for(int j=0;j<m;j++)if(single[j]>=0){
                for(int f:rows[j])if(cols[f].size()>1){single[j]=-2;break;}
            }
            for(int f=0;f<n;f++){
                const auto& v=cols[f];
                if(v.empty())continue;
                if(v.size()==1){
                    if(single[v[0]]!=f){fr[f]=1;cd++;}
                    continue;
                }
                int j0=v[0];
                for(int j:v)if(rows[j].size()<rows[j0].size())j0=j;
                if(rows[j0].size()>900)continue;
                for(int g:rows[j0])if(f!=g && !fr[g]){
                    auto& w=cols[g];
                    if(w.size()<v.size() || (w.size()==v.size() && !cheaper(g,f))) continue;
                    if(includes(w.begin(),w.end(),v.begin(),v.end())){fr[f]=1;cd++;break;}
                }
            }
            // If satisfying constraint i always satisfies j, remove j. Compare against the
            // original rows of this pass so simultaneously removed columns cannot hide a miss.
            for(int j=0;j<m;j++){
                auto& v=rows[j];
                if(v.empty())continue;
                int f0=v[0];
                for(int f:v)if(cols[f].size()<cols[f0].size())f0=f;
                for(int k:cols[f0])if(k!=j && !rr[k]){
                    auto& w=rows[k];
                    if(w.size()>v.size() || (w.size()==v.size() && k>j))continue;
                    if(includes(v.begin(),v.end(),w.begin(),w.end())){rr[j]=1;rd++;break;}
                }
            }
        }
        size_t remaining=0;vector<int> count(m);
        for(auto e:edges)if(!fr[e.f] && !rr[e.r]){
            edges[remaining++]=e;count[e.r]++;
        }
        for(int r=0;r<m;r++)if(!rr[r] && !rows[r].empty() && !count[r])throw runtime_error("empty row");
        cout<<p<<" pass "<<pass<<" fixed "<<force<<" dominated columns "<<cd<<" rows "<<rd<<" left "<<remaining<<endl;
        if(remaining==edges.size())break;
        edges.resize(remaining);
    }
    write_file(p+"_fixed.bin",chosen);
    write_file(p+"_kernel.bin",edges);
}


#endif
