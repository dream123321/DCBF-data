// MPtrj 12-23. Use frozen per-frame distinct bin ids, with optional typical-formula constraints.
#include <bits/stdc++.h>
using namespace std;
using LL=long long;
const int B=846332, M=B+96114, N=1496575;
template<class T>vector<T> readvec(string path, int skip=0) {
 ifstream q(path,ios::binary|ios::ate); if(!q)throw runtime_error(path);
 LL s=LL(q.tellg())-skip;assert(s%sizeof(T)==0);
 vector<T> v(s/sizeof(T));q.seekg(skip);q.read((char*)v.data(),s);assert(q);return v;
}
vector<LL> off;
vector<int> bins,rep,sup(M),start(M+1),rev;
struct Edges {
 int i; bool chem;
 template<class F>void each(F fn)const{
  for(int p=off[i];p<off[i+1];p++)fn(bins[p]);
  if(chem&&rep[i]>=0)fn(B+rep[i]);
 }
};
void init(string path){
 off=readvec<LL>(path+"/mp_offsets.npy",128);bins=readvec<int>(path+"/mp_states.npy",128);rep=readvec<int>(path+"/mp_rep.bin");
 assert(off.size()==N+1 && off[N]==bins.size() && rep.size()==N);
 vector<int> stamp(B,-1);
 for(int i=0;i<N;i++)Edges{i,true}.each([&](int b){assert(b>=0&&b<M);if(b<B){assert(stamp[b]!=i);stamp[b]=i;}sup[b]++;});
 for(int b=0;b<M;b++){assert(sup[b]);start[b+1]=start[b]+sup[b];}
 rev.resize(start[M]);auto w=start;
 for(int i=0;i<N;i++)Edges{i,true}.each([&](int b){rev[w[b]++]=i;});
 cout<<"graph ready "<<bins.size()<<" "<<rev.size()<<endl;
}
struct Plan{
 vector<int> c,goal,order;
 vector<char> used;
 bool chem; int K;
 Plan(int k,bool cf):c(M),goal(M),used(N),chem(cf),K(k){for(int b=0;b<M;b++)goal[b]=b<B?min(K,sup[b]):int(cf);}
 void mod(int i,int d){
  assert(int(used[i])+d==0||int(used[i])+d==1);used[i]+=d;
  Edges{i,chem}.each([&](int b){c[b]+=d;});
 }
 void put(int i){order.push_back(i);mod(i,1);}
 void save(string path){
  int n=0,n1=0,n2=0,n3=0,t=0,miss=0;
  ofstream out(path+".bin",ios::binary);
  for(int i=0;i<N;i++)if(used[i]){n++;out.write((char*)&i,4);}
  for(int b=0;b<M;b++){if(b<B){n1+=c[b]>0;n2+=c[b]>=2;n3+=c[b]>=3;}else t+=c[b]>0;miss+=c[b]<goal[b];}
  cout<<path<<" selected "<<n<<" hits "<<n1<<" >=2 "<<n2<<" >=3 "<<n3<<" reps "<<t<<" miss "<<miss<<endl;
 }
 bool canDrop(int i){
  bool yes=true;Edges{i,chem}.each([&](int b){if(c[b]<=goal[b])yes=false;});return yes;
 }
 int prune(){
  int n=0;for(auto it=order.rbegin();it!=order.rend();it++)if(used[*it]&&canDrop(*it)){mod(*it,-1);n++;}return n;
 }
 // Mandatory picks, then dynamic capped marginal gain on the remaining demands.
 void greedy(string tag){
  for(int b=0;b<M;b++)if(sup[b]==goal[b])for(int k=start[b];k<start[b+1];k++)if(!used[rev[k]])put(rev[k]);
  cout<<tag<<" mandatory "<<order.size()<<endl;
  priority_queue<pair<int,int>> pq;
  vector<int> gain(N);
  for(int i=0;i<N;i++)if(!used[i]){
   Edges{i,chem}.each([&](int b){gain[i]+=(c[b]<goal[b]);});
   if(gain[i])pq.emplace(gain[i],-i);
  }
  while(pq.size()){
   auto [v,neg]=pq.top();pq.pop();int i=-neg;
   if(v!=gain[i]){if(gain[i])pq.emplace(gain[i],neg);continue;}
   put(i);
   Edges{i,chem}.each([&](int b){if(c[b]==goal[b])for(int j=start[b];j<start[b+1];j++)gain[rev[j]]--;});
  }
  save(tag+"_greedy");prune();save(tag+"_pruned");
 }
 // Search 1-in for 2-or-more out exchanges using current tight constraints.
 void shrink(string tag){
  vector<int> need(N),visited(N),cand;
  for(int pass=0;pass<20;pass++){
   int saved=0;fill(visited.begin(),visited.end(),-1);
   for(int i=0;i<N;i++)if(!used[i]){
    cand.clear();
    Edges{i,chem}.each([&](int b){if(c[b]==goal[b])for(int j=start[b];j<start[b+1];j++){
     int g=rev[j];if(!used[g])continue;
     if(visited[g]!=i){visited[g]=i;need[g]=0;cand.push_back(g);}need[g]++;
    }});
    if(cand.size()<2)continue;
    vector<int> possible;
    for(int g:cand){
     int h=0;Edges{g,chem}.each([&](int b){h+=c[b]==goal[b];});
     if(need[g]>=h)possible.push_back(g);
    }
    if(possible.size()<2)continue;
    mod(i,1);vector<int> removed;
    for(int g:possible)if(canDrop(g)){mod(g,-1);removed.push_back(g);}
    if(removed.size()>1){saved+=removed.size()-1;order.push_back(i);}
    else{for(int g:removed)mod(g,1);mod(i,-1);}
   }
   saved+=prune();cout<<tag<<" swap pass "<<pass<<" net "<<saved<<endl;
   if(!saved)break;
  }
  save(tag+"_swap");
 }
 // Fixed-cardinality local search. Require full E coverage after every exchange.
 // At each removal, try all feasible replacements via the rarest private constraint.
 void improve(const string& minimum, string tag){
  auto base=readvec<int>(minimum);
  for(int i:base){
   if(i<0||i>=N||used[i])throw runtime_error("Invalid or repeated initial frame");
   put(i);
  }
  if(*min_element(c.begin(),c.end())<1)throw runtime_error("Initial selection leaves a constraint uncovered");
  auto verify=[&](){
   if(count(used.begin(),used.end(),char(1))!=int(base.size())||
      *min_element(c.begin(),c.end())<1)throw runtime_error("Lost minimum cardinality or coverage");
  };
  ofstream log(tag+"_moves.csv");log<<"pass,out,in,gain3,gain2\n";
  ofstream passes(tag+"_passes.csv");passes<<"pass,exchanges,gain3,gain2\n";
  for(int pass=0;;pass++){
   int moves=0,delta=0,delta2=0;
   for(int& i:base){
    int rare=-1,priv=0;pair<int,int> cost={0,0};
    Edges{i,true}.each([&](int b){
     if(c[b]==1){priv++;if(rare<0||sup[b]<sup[rare])rare=b;}
     if(b<B){cost.first+=(c[b]==3);cost.second+=(c[b]==2);}
    });
    if(!priv)throw runtime_error("A redundant frame cannot be part of a minimum cover");
    if(sup[rare]==1)continue;
    mod(i,-1);int best=i;auto val=cost;
    for(int k=start[rare];k<start[rare+1];k++){
     int f=rev[k];if(f==i||used[f])continue;
     int fill=0;pair<int,int> gain={0,0};
     Edges{f,true}.each([&](int b){fill+=c[b]==0;if(b<B){gain.first+=c[b]==2;gain.second+=c[b]==1;}});
     if(fill==priv&&gain>val){val=gain;best=f;}
    }
    mod(best,1);
    if(best!=i){moves++;delta+=val.first-cost.first;delta2+=val.second-cost.second;
     log<<pass<<","<<i<<","<<best<<","<<val.first-cost.first<<","<<val.second-cost.second<<"\n";i=best;}
   }
   cout<<tag<<" pass "<<pass<<" exchanges "<<moves<<" gain3 "<<delta<<" gain2 "<<delta2<<endl;
   verify();
   passes<<pass<<","<<moves<<","<<delta<<","<<delta2<<"\n";
   if(!log||!passes)throw runtime_error("Cannot write exchange history");
   if(!moves)break;
  }
  save(tag);
 }
};
int main(int argc,char**argv){
 if(argc==5&&string(argv[2])=="improve"){
  init(argv[1]);
  Plan(1,true).improve(argv[3],argv[4]);
 }else if(argc==3&&string(argv[2])=="adaptive"){
  init(argv[1]);
  for(int k:{1,3}){string tag="depth"+to_string(k);Plan q(k,true);q.greedy(tag);q.shrink(tag);}
 }else{
  cerr<<"Use python run.py for the two-stage selector. Native usage: marginal GRAPH improve MINIMUM.bin TAG | marginal GRAPH adaptive\n";
  return 2;
 }
}
