function v=tlp_cm_value(kind,X,Y,B,lambda,tau,variance,op)
% Exact capped-L1 objective; intercept is unpenalized. Supports SA statistics.
C=op.sample_count;D=size(B,1);v=zeros(D,1);
obs=ones(size(X,1),1);if isfield(op,'observation_weights'),obs=op.observation_weights(:);end
for j=1:D
 b=B(j,:);
 if strcmp(kind,'gaussian')
  if isfield(op,'statsG')
   rss=op.statsZZ(j)-2*op.statsH(j,:)*b'+b*op.statsG*b';
  else
   rss=sum(obs.*(Y(:,j)-X*b').^2)/C;
  end
  loss=rss/(2*variance(j));
 else
  eta=X*b';loss=sum(obs.*(dde_softplus(eta)-Y(:,j).*eta))/C;
 end
 v(j)=loss+lambda*sum(min(abs(b(2:end)),tau));
end
end
