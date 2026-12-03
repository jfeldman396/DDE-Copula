function report=check_rl_shared_engine(out)
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
assert(java.io.File(out).isAbsolute()&&~isfolder(out)&&~isfile(out));
oldpath=path;oldcwd=pwd;oldrng=rng;cleanup=onCleanup(@()restore(oldpath,oldcwd,oldrng));mkdir(out);
addpath(genpath(fullfile(repo,'Algorithms','DDE','CopDDE')));addpath(fullfile(repo,'Algorithms','DDE','cavi'),'-begin');addpath(fullfile(repo,'Scripts','DDE','tests'));cd(out);
rng(823);N=32;J=8;K1=4;K2=2;
a=struct('A1',double(rand(N,K1)<.5),'A2',double(rand(N,K2)<.5),'B1',randn(J,K1+1)*.4,'B2',randn(K1,K2+1)*.4,'Z',randn(N,J),'gamma',ones(J,1),'prop',[.4 .6]);
R=ceil(4*normcdf(a.Z));R(1:4:end,1)=NaN;
input=struct('initial',a,'R',R,'n',N,'J',J,'algorithm_seed',10291,'replication',1,'blocks',[2 2]);arm=pfs_arm(1);
cfg=r1tune_config(struct('tau',.1,'alpha1',K1,'alpha2',K2));
% Existing CSP execution must be bit-for-bit unchanged through SA onset.
old=baseline_full_cavi_fit(input,arm,'',95,true,false,true,cfg);
new=full_cavi_fit(input,arm,'',95,true,false,true,cfg);
keys={'A1','A2','Z','B1','B2','gamma','prop','theta','theta2','state1','state2','active1','active2','accum','objective_accum','csp_penalty_accum','history','iteration','stabilized','stable_checks','rng'};
for k=1:numel(keys),assert(isequaln(old.(keys{k}),new.(keys{k})),keys{k});end
fprintf('PASS CSP path unchanged through iteration95\n');
% Direct latent replay confirms same first transition, INCLUDING missing ranks.
tlp=cfg;tlp.loading_penalty='tlp';tlp.csp_penalty_averaging=false;
one=full_cavi_fit(input,arm,'',1,true,false,true,tlp);
beta=r1tune_beta(1,tlp.beta0);rng(mod(input.algorithm_seed+10007+1,2^32-1),'twister');
[A1,A2]=full_cavi_binary(a.A1,a.A2,a.Z,a.B1,a.B2,a.gamma,a.prop,input.blocks,1,beta,[0 0],'CP',struct('vi_layers',[true true]));
rng(mod(input.algorithm_seed+10007+2,2^32-1),'twister');mu=[ones(N,1) A1]*a.B1';Z=a.Z;
for j=1:J,Z(:,j)=cma_column(Z(:,j),R(:,j),mu(:,j),a.gamma(j)/beta,2,'sequential');end
assert(isequal(A1,one.A1)&&isequal(A2,one.A2)&&isequal(Z,one.Z));dde_assert_rank_consistency(one.Z,R);
S=struct('G',[ones(N,1) A1]'*[ones(N,1) A1],'H',[ones(N,1) A1]'*Z,'ZZ',sum(Z.^2,1)');
% CM diagnostics are pre-threshold; use zero threshold-equivalent comparison via
% exact variance identity on a checkpoint before post-CM thresholding only when
% coefficients survive. General gamma identity is checked by direct solver replay.
op=struct('sample_count',1,'tolerance',1e-6,'max_iterations',1000,'statsG',S.G,'statsH',S.H','statsZZ',S.ZZ);
[B,s]=tlp_cm('gaussian',[ones(N,1) A1],Z,a.B1,N^.25,tlp.tau,a.gamma/beta,op,'sao_cm');
rss=S.ZZ-2*sum(B.*S.H',2)+sum((B*S.G).*B,2);g=(1+.5*beta*max(rss,0))/(2+.5*beta*N);assert(max(abs(g-one.gamma))<1e-12);
assert(all(s.objective_after<=s.objective_before+1e-8));
% Compare compressed and explicit weighted objectives at independent candidates.
rng(92);X=[ones(N,1) double(rand(N,K1)<.5)];Z=randn(N,J);B=randn(J,K1+1);g=.2+rand(J,1);obs=.2+rand(N,1);lambda=2;tau=.3;
o=struct('sample_count',1,'tolerance',1e-6,'max_iterations',1000,'observation_weights',obs);st=o;st.statsG=X'*(X.*obs);st.statsH=Z'*(X.*obs);st.statsZZ=sum(Z.^2.*obs,1)';
v1=tlp_cm_value('gaussian',X,Z,B,lambda,tau,g,o);v2=tlp_cm_value('gaussian',X,Z,B,lambda,tau,g,st);err=max(abs(v1-v2));assert(err<1e-10);
% Averaged binary counts equal explicit history with the same rho weights.
A1=double(rand(N,K1)<.5);A2=double(rand(N,K2)<.5);C1=foa_accumulate([],A1,A2,1);D1=double(rand(N,K1)<.5);D2=double(rand(N,K2)<.5);rho=2^(-.7);C=foa_accumulate(C1,D1,D2,rho);BB=randn(K1,K2+1);g=ones(K1,1);
o=struct('sample_count',1,'tolerance',1e-6,'max_iterations',1000);st=o;st.observation_weights=C.N;
v1=(1-rho)*tlp_cm_value('logistic',[ones(N,1) A2],A1,BB,lambda,tau,g,o)+rho*tlp_cm_value('logistic',[ones(N,1) D2],D1,BB,lambda,tau,g,o);
v2=tlp_cm_value('logistic',[ones(size(C.config,1),1) C.config],C.T./C.N,BB,lambda,tau,g,st);err=max([err;abs(v1-v2)]);assert(err<1e-10);
[~,s]=tlp_cm('logistic',[ones(size(C.config,1),1) C.config],C.T./C.N,BB,lambda,tau,g,st,'foa_cm');assert(all(s.objective_after<=s.objective_before+1e-8));
% Complete SA schedule, exact checkpoint resume, shared stopping and mode guards.
whole=full_cavi_fit(input,arm,'',95,true,false,true,tlp);
assert(whole.trace{80}.rho==1&&whole.trace{90}.rho==1&&whole.trace{91}.rho==2^(-.7));
assert(whole.trace{30}.beta==1&&whole.trace{60}.lambda==1);
checkpoint=fullfile(out,'resume.mat');record=full_cavi_fit(input,arm,'',90,true,false,true,tlp);save(checkpoint,'record','-v7.3');resumed=full_cavi_fit(input,arm,checkpoint,95,true,false,true,tlp);
for key={'A1','A2','Z','B1','B2','gamma','prop','accum','objective_accum','history','stoplog','rng'},assert(isequaln(whole.(key{1}),resumed.(key{1})),key{1});end
try,full_cavi_fit(input,arm,checkpoint,96,true,false,true,cfg);error('test:missing_error');catch e,assert(strcmp(e.identifier,'CAVI:PenaltyResumeMismatch'));end
h=repmat(whole.history(end),120,1);[stable,d]=lsa_stop(h,120,arm,lsa_protocol);assert(stable&&d.eligible);
report=struct('passed',true,'CSP_unchanged_95_iterations',true,'binary_and_collapsed_maxima_exact_replay',true,'missing_rank_data',true,'variance_update_exact_replay',true,'objective_max_error',err,'TLPCM_nonincreasing',true,'TLP_resume_exact',true,'incompatible_checkpoint_rejected',true,'shared_schedule_and_stopping',true);
f=fopen(fullfile(out,'REPORT.json'),'w');fprintf(f,'%s\n',jsonencode(report,PrettyPrint=true));fclose(f);disp(report);
end

function restore(p,d,r),cd(d);path(p);rng(r);end
