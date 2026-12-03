function [B,info]=tlp_cm(kind,X,Y,B,lambda,tau,variance,op,solver)
% Majorize the fixed truncated-L1 penalty using the shared convex CM solvers.
% Inner plus outer CM work shares the DDE cap; no 10-step legacy fmincon.
% Reports local surrogate stationarity, never a global nonconvex optimum.
assert(lambda>=0&&isfinite(lambda)&&tau>0&&isfinite(tau));
assert(op.max_iterations>=1&&op.tolerance>0);
lo=-10*ones(1,size(B,2));if strcmp(kind,'logistic'),lo(1)=-5;end
B=min(max(B,lo),10);start=B;before=tlp_cm_value(kind,X,Y,B,lambda,tau,variance,op);
D=size(B,1);total=zeros(D,1);used=0;outer=0;rejected=false(D,1);
while used<op.max_iterations
 outer=outer+1;old=B;oldValue=tlp_cm_value(kind,X,Y,B,lambda,tau,variance,op);
 weights=lambda*double(abs(B)<tau);weights(:,1)=0;
 step=op;step.max_iterations=op.max_iterations-used;
 [candidate,s]=feval(solver,kind,X,Y,B,weights,variance,step);
 newValue=tlp_cm_value(kind,X,Y,candidate,lambda,tau,variance,op);
 bad=newValue>oldValue+1e-9*(1+abs(oldValue));
 candidate(bad,:)=B(bad,:);rejected=rejected|bad|s.rejected;
 B=candidate;total=total+s.iterations;used=used+max(1,max(s.iterations));
 next=lambda*double(abs(B)<tau);next(:,1)=0;
 same=all(next==weights,2);
 s.converged=s.converged&same&~bad;
 if all(s.converged)||isequal(B,old),break;end
end
info=s;info.iterations=total;info.majorization_steps=outer;
info.rejected=rejected;info.objective_before=before;
info.objective_after=tlp_cm_value(kind,X,Y,B,lambda,tau,variance,op);
info.stationarity='local capped-L1 majorization; not global optimality';
% Residual from the last surrogate is inapplicable if its cap pattern changed.
info.scaled_kkt_residual(~same)=Inf;info.converged=info.converged&~rejected;
assert(all(total<=op.max_iterations));
assert(all(info.objective_after<=before+1e-8*(1+abs(before))));
end
