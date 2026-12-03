function cfg=r1tune_config(cfg)
% Shared MAP defaults; CSP penalties join likelihood averaging in SAEM.
if nargin<1,cfg=struct;end
defaults=struct('spike1',.05,'spike2',.1,'tau',NaN,'beta0',.7,'alpha1',15,'alpha2',5,'csp_penalty_averaging',true,'loading_penalty','csp','tlp_lambda',NaN);
for key=string(fieldnames(defaults))'
 if ~isfield(cfg,key),cfg.(key)=defaults.(key);end
end
assert(ismember(cfg.loading_penalty,{'csp','tlp'}),'CAVI:PenaltyMode');
assert(isnan(cfg.tlp_lambda)||(isscalar(cfg.tlp_lambda)&&isfinite(cfg.tlp_lambda)&&cfg.tlp_lambda>=0),'CAVI:TLPLambda');
assert(islogical(cfg.csp_penalty_averaging)&&isscalar(cfg.csp_penalty_averaging),'CAVI:CSPMode','csp_penalty_averaging must be a logical scalar.');
assert(cfg.spike1>0 && cfg.spike2>0 && cfg.alpha1>0 && cfg.alpha2>0);
assert(cfg.beta0>0 && cfg.beta0<=1);
assert(isnan(cfg.tau) || (isfinite(cfg.tau) && cfg.tau>=0));
end
