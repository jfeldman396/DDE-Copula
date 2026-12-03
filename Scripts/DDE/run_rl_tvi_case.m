function record=run_rl_tvi_case(inputFile,out)
% Shared DDE engine with fixed truncated lasso, using a saved native15/5 input.
assert(java.io.File(out).isAbsolute() && ~isfolder(out) && ~isfile(out));
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
oldpath=path;oldcwd=pwd;oldrng=rng;cleanup=onCleanup(@()restore(oldpath,oldcwd,oldrng));
mkdir(out);cd(out);
addpath(genpath(fullfile(repo,'Algorithms','DDE','CopDDE')));
addpath(fullfile(repo,'Algorithms','DDE','cavi'),'-begin');
addpath(fullfile(repo,'Utilities'),fullfile(repo,'Algorithms'));
addpath(fullfile(repo,'Algorithms','Native15_5','frozen','common'));
settings=parallel.Settings;settings.Pool.AutoCreate=false;
s=load(inputFile,'record');input=s.record;J=input.J;N=input.n;
a=input.initial;assert(isequal(size(a.B1),[J 16])&&isequal(size(a.B2),[15 6]));
% Use the exact saved DDE initialization; never rebuild it for the comparator.
initial=a;timer=tic;arm=pfs_arm(1);
cfg=r1tune_config(struct('loading_penalty','tlp','csp_penalty_averaging',false));
fit=full_cavi_fit(input,arm,'',arm.cap,true,false,true,cfg);
gamma=fit.gamma;Z=fit.Z;prop=fit.prop;B1=fit.B1;B2=fit.B2;
iterations=fit.iteration;trace=fit.trace;
seconds=toc(timer);dde_assert_rank_consistency(Z,input.R);
t=load(fullfile(repo,'Algorithms','Native15_5','frozen','truth',sprintf('truth_J%d.mat',J)),'truth');truth=t.truth;
truth.B1_unscaled=truth.B1_unscaled(:,1:16);truth.B1_scaled=truth.B1_scaled(:,1:16);truth.B2=truth.B2(1:15,1:6);
[b1,b2]=revision_align_poisson(B1,B2,truth);mu=mean(Z,1)';sd=std(Z,0,1)';assert(all(sd>0));b1=[(b1(:,1)-mu)./sd,b1(:,2:end)./sd];
record=struct('method','truncated_lasso_RL_shared_DDE_engine','J',J,'n',N,'replication',input.replication,'input_path',inputFile,'data_seed',input.data_seed,'algorithm_seed',input.algorithm_seed,'initial',initial,'B1',B1,'B2',B2,'gamma',gamma,'prop',prop,'Z_mean',mu,'Z_sd',sd,'B1_aligned',b1,'B2_aligned',b2,'MSE1',mean((b1-truth.B1_scaled).^2,'all'),'MSE2',mean((b2-truth.B2).^2,'all'),'iterations',iterations,'seconds',seconds,'trace',{trace},'stabilized',fit.stabilized,'stoplog',{fit.stoplog},'engine','full_cavi_fit','rank_sampler','cma_column','fit_config',cfg);
save(fullfile(out,'result.mat'),'record','-v7.3');
save(fullfile(out,'fit.mat'),'fit','-v7.3');
summary=rmfield(record,{'initial','B1','B2','gamma','prop','Z_mean','Z_sd','B1_aligned','B2_aligned','trace','stoplog','fit_config'});
fid=fopen(fullfile(out,'SUMMARY.json'),'w');fprintf(fid,'%s\n',jsonencode(summary,PrettyPrint=true));fclose(fid);
end
function restore(p,d,r),cd(d);path(p);rng(r);end
