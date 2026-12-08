function [bestPos, bestScore, curve, nfe, diagnostics] = ADESS(pop, maxFE, lb, ub, dim, fobj, nPoints, opts)
%ADESS Adaptive Differential Evolution with Sparrow-role Search.
%   A success-history DE backbone competes with rand/1 and a translation-
%   invariant sparrow-role proposal. An online UCB allocator assigns each
%   offspring slot to an operator. Opposition-based initialization, archive
%   trials, local probes, and all offspring consume the same strict FE budget.
%   Optional development candidates include stagnationRestart,
%   latinHypercubeInitialization, and eigenvectorCrossover; all are disabled
%   by default and require independent validation before promotion.
%
%   This is a research candidate (development name ADESS), not an established
%   state-of-the-art method. CEC2022 results used while tuning it are
%   development results and must not be presented as independent validation.

if nargin < 7 || isempty(nPoints), nPoints = 101; end
if nargin < 8 || isempty(opts), opts = struct(); end
defaults = struct('initialOpposition',true,'adaptiveAllocation',true, ...
    'sparrowOperator',true,'linearPopulationReduction',true, ...
    'coordinateProbe',false,'covarianceProbe',false,'rankBiasedDonor',false, ...
    'stagnationRestart',false,'restartStallGenerations',10,'restartSpread',0.05, ...
    'restartFraction',0.10,'restartMaxEvents',2,'restartCooldown',12, ...
    'restartStartProgress',0.25,'restartEndProgress',0.90, ...
    'latinHypercubeInitialization',false,'eigenvectorCrossover',false, ...
    'eigenvectorCrossoverProbability',0.4, ...
    'strategySpecificMemory',true,'nonstationaryAllocator',false, ...
    'allocatorDecay',0.985,'allocatorExploration',0.15,'allocatorTemperature',6, ...
    'initialPopulationFactor',12, ...
    'minPopulation',4,'memorySize',5,'pBestStart',0.20,'pBestEnd',0.08, ...
    'ucbExploration',0.7,'localProbeProbability',0.02);
fields = fieldnames(opts);
for k = 1:numel(fields)
    if ~isfield(defaults,fields{k}), error('ADESS:Option','Unknown option: %s',fields{k}); end
    defaults.(fields{k}) = opts.(fields{k});
end
cfg = defaults;
assert(isscalar(cfg.pBestStart) && isfinite(cfg.pBestStart) && cfg.pBestStart>0 && cfg.pBestStart<=1 && ...
    isscalar(cfg.pBestEnd) && isfinite(cfg.pBestEnd) && cfg.pBestEnd>0 && cfg.pBestEnd<=1, ...
    'ADESS:PBest','pBestStart and pBestEnd must lie in (0,1].');
flags = {'initialOpposition','adaptiveAllocation','sparrowOperator', ...
    'linearPopulationReduction','coordinateProbe','covarianceProbe','rankBiasedDonor', ...
    'stagnationRestart','latinHypercubeInitialization', ...
    'eigenvectorCrossover','strategySpecificMemory','nonstationaryAllocator'};
for k=1:numel(flags)
    v=cfg.(flags{k});
    if ~isscalar(v) || ~(islogical(v) || isnumeric(v)) || ~isfinite(double(v)) || ~(v==0 || v==1)
        error('ADESS:Option','%s must be logical.',flags{k});
    end
    cfg.(flags{k})=logical(v);
end
assert(isscalar(cfg.eigenvectorCrossoverProbability) && ...
    isfinite(cfg.eigenvectorCrossoverProbability) && ...
    cfg.eigenvectorCrossoverProbability>=0 && cfg.eigenvectorCrossoverProbability<=1, ...
    'ADESS:EigenCrossover','eigenvectorCrossoverProbability must lie in [0,1].');
assert(isscalar(cfg.allocatorDecay) && isfinite(cfg.allocatorDecay) && ...
    cfg.allocatorDecay>0 && cfg.allocatorDecay<=1, ...
    'ADESS:Allocator','allocatorDecay must lie in (0,1].');
assert(isscalar(cfg.allocatorExploration) && isfinite(cfg.allocatorExploration) && ...
    cfg.allocatorExploration>=0 && cfg.allocatorExploration<1, ...
    'ADESS:Allocator','allocatorExploration must lie in [0,1).');
assert(isscalar(cfg.allocatorTemperature) && isfinite(cfg.allocatorTemperature) && ...
    cfg.allocatorTemperature>0, ...
    'ADESS:Allocator','allocatorTemperature must be positive.');
assert(isscalar(cfg.restartStallGenerations) && isfinite(cfg.restartStallGenerations) && ...
    cfg.restartStallGenerations>=1 && cfg.restartStallGenerations==floor(cfg.restartStallGenerations), ...
    'ADESS:Restart','restartStallGenerations must be a positive integer.');
assert(isscalar(cfg.restartSpread) && isfinite(cfg.restartSpread) && ...
    cfg.restartSpread>=0 && cfg.restartSpread<=1 && ...
    isscalar(cfg.restartFraction) && isfinite(cfg.restartFraction) && ...
    cfg.restartFraction>0 && cfg.restartFraction<=0.5, ...
    'ADESS:Restart','restartSpread must lie in [0,1] and restartFraction in (0,0.5].');
assert(isscalar(cfg.restartMaxEvents) && isfinite(cfg.restartMaxEvents) && ...
    cfg.restartMaxEvents>=0 && cfg.restartMaxEvents==floor(cfg.restartMaxEvents) && ...
    isscalar(cfg.restartCooldown) && isfinite(cfg.restartCooldown) && ...
    cfg.restartCooldown>=1 && cfg.restartCooldown==floor(cfg.restartCooldown), ...
    'ADESS:Restart','restartMaxEvents must be a nonnegative integer and restartCooldown a positive integer.');
assert(isscalar(cfg.restartStartProgress) && isfinite(cfg.restartStartProgress) && ...
    isscalar(cfg.restartEndProgress) && isfinite(cfg.restartEndProgress) && ...
    cfg.restartStartProgress>=0 && cfg.restartStartProgress<cfg.restartEndProgress && ...
    cfg.restartEndProgress<=1, ...
    'ADESS:Restart','Restart progress window must satisfy 0 <= start < end <= 1.');
if isscalar(lb), lb=repmat(lb,1,dim); else, lb=lb(:)'; end
if isscalar(ub), ub=repmat(ub,1,dim); else, ub=ub(:)'; end
assert(numel(lb)==dim && numel(ub)==dim && all(isfinite(lb)) && all(isfinite(ub)) && all(ub>lb), ...
    'ADESS:Bounds','Invalid bounds.');
assert(isscalar(maxFE) && maxFE>=1 && maxFE==floor(maxFE),'ADESS:Budget','maxFE must be a positive integer.');
assert(isscalar(nPoints) && nPoints>=1 && nPoints==floor(nPoints),'ADESS:Curve','nPoints must be a positive integer.');

initialNP = min(max(4,round(cfg.initialPopulationFactor*dim)), max(4,floor(maxFE/(1+double(cfg.initialOpposition)))));
initialNP = min(initialNP,maxFE);
minNP = min(max(4,round(cfg.minPopulation)),initialNP);
H=max(1,round(cfg.memorySize));
nStrategyOps=2+double(cfg.sparrowOperator);
memoryColumns=1+double(cfg.strategySpecificMemory)*(nStrategyOps-1);
memoryF=0.5*ones(H,memoryColumns); memoryCR=0.5*ones(H,memoryColumns);
memoryAt=ones(1,memoryColumns);
if cfg.latinHypercubeInitialization
    unitDesign=zeros(initialNP,dim);
    for d=1:dim
        unitDesign(:,d)=((randperm(initialNP)'-1)+rand(initialNP,1))/initialNP;
    end
    X=lb+unitDesign.*(ub-lb);
else
    X=lb+rand(initialNP,dim).*(ub-lb);
end
fitness=inf(initialNP,1); nfe=0;
bestPos=X(1,:); bestScore=inf;
history=inf(1,maxFE);
archive=zeros(0,dim); archiveLimit=max(1,round(1.4*initialNP));
% Strategy arms update F/CR memories; covariance and coordinate probes do not.
nAllocatorOps=nStrategyOps+double(cfg.covarianceProbe);
nOps=nAllocatorOps+double(cfg.coordinateProbe)+double(cfg.stagnationRestart);
opCount=zeros(1,nOps); opReward=zeros(1,nOps); opEvaluations=zeros(1,nOps);
opSuccesses=zeros(1,nOps); operatorNames={'current-to-pbest/1','rand/1'};
if cfg.sparrowOperator, operatorNames{end+1}='sparrow-role-difference'; end
if cfg.covarianceProbe, operatorNames{end+1}='covariance-refinement'; end
coordinateArm=nAllocatorOps+1;
if cfg.coordinateProbe, operatorNames{end+1}='coordinate-probe'; end
restartArm=nAllocatorOps+double(cfg.coordinateProbe)+1;
if cfg.stagnationRestart, operatorNames{end+1}='stagnation-restart'; end
covarianceArm=nStrategyOps+1;
generation=0;
bestStall=0; restartEvents=0; lastRestartGeneration=-inf; restartHistory=zeros(0,3);
eigenCrossoverCount=0; eigenCrossoverSuccesses=0;

% Opposition-based initialization uses 2*NP real evaluations. Select NP from
% the evaluated union; this cost is never hidden from the caller.
if cfg.initialOpposition && nfe+2*initialNP<=maxFE
    XO=bsxfun(@minus,bsxfun(@plus,lb,ub),X);
    pool=[X;XO]; pf=inf(2*initialNP,1);
    for q=1:size(pool,1), pf(q)=evaluate(pool(q,:),0); end
    [fitness,ord]=sort(pf,'ascend'); X=pool(ord(1:initialNP),:); fitness=fitness(1:initialNP);
else
    for q=1:initialNP, fitness(q)=evaluate(X(q,:),0); end
end

while nfe<maxFE
    generation=generation+1;
    bestBefore=bestScore;
    np=size(X,1); [fitness,ord]=sort(fitness,'ascend'); X=X(ord,:);
    oldX=X; oldFit=fitness;
    oldArchive=archive; newArchive=zeros(0,dim);
    progress=min(1,nfe/maxFE);
    pFrac=cfg.pBestStart+(cfg.pBestEnd-cfg.pBestStart)*progress;
    pCount=max(2,min(np,ceil(pFrac*np)));
    nGenerate=min(np,maxFE-nfe);
    trialFit=inf(nGenerate,1); trialX=zeros(nGenerate,dim);
    Fs=zeros(nGenerate,1); CRs=zeros(nGenerate,1); arms=zeros(nGenerate,1); gains=zeros(nGenerate,1);
    prob=operatorProbabilities();
    normalizedSpread=mean(std(X,0,1)./(ub-lb));
    restartNow=cfg.stagnationRestart && bestStall>=cfg.restartStallGenerations && ...
        progress>=cfg.restartStartProgress && progress<=cfg.restartEndProgress && ...
        normalizedSpread<cfg.restartSpread && restartEvents<cfg.restartMaxEvents && ...
        generation-lastRestartGeneration>=cfg.restartCooldown && nGenerate==np;
    restartCount=max(1,round(cfg.restartFraction*np));
    if restartNow
        restartEvents=restartEvents+1;
        lastRestartGeneration=generation;
        restartHistory(end+1,:)=[generation nfe normalizedSpread]; %#ok<AGROW>
    end
    covarianceRoot=[]; eliteCount=0;
    if cfg.covarianceProbe
        eliteCount=max(3,min(np,ceil(0.25*np)));
        elite=oldX(1:eliteCount,:);
        C=cov(elite,1);
        C=real((C+C')/2);
        varianceScale=max(0,mean(diag(C)));
        ridge=max(eps,1e-8*max(1,varianceScale));
        [V,E]=eig(C);
        eigenvalues=max(real(diag(E)),ridge);
        covarianceRoot=real(V*diag(sqrt(eigenvalues)));
    end
    eigenBasis=[]; eigenCenter=[];
    if cfg.eigenvectorCrossover && np>=2*dim+2
        % Estimate the rotation from the better half of the population and
        % keep it fixed for this generation. The size gate avoids estimating
        % a high-dimensional basis from a very small late-stage population.
        eigenEliteCount=max(dim+1,ceil(np/2));
        eigenElite=oldX(1:eigenEliteCount,:);
        eigenCenter=mean(eigenElite,1);
        C=cov(eigenElite,1);
        C=real((C+C')/2);
        if all(isfinite(C(:)))
            [Q,L]=eig(C);
            if all(isfinite(Q(:))) && all(isfinite(L(:)))
                eigenBasis=real(Q);
            else
                eigenCenter=[];
            end
        else
            eigenCenter=[];
        end
    end
    for ii=1:nGenerate
        target=ii;
        useEigen=false;
        isRestart=restartNow && target>np-restartCount;
        if isRestart
            arm=restartArm;
        else
            arm=chooseArm(prob);
        end
        banditReward=0;
        if isRestart
            if rand()<0.5
                radius=0.25*(ub-lb);
                localLow=max(lb,bestPos-radius); localHigh=min(ub,bestPos+radius);
                trial=localLow+rand(1,dim).*(localHigh-localLow);
            else
                trial=lb+rand(1,dim).*(ub-lb);
            end
            F=0; CR=1;
        elseif cfg.coordinateProbe && arm==coordinateArm
            trial=oldX(target,:);
            d=randi(dim); step=0.1*(ub(d)-lb(d))*max(0.01,1-progress);
            trial(d)=trial(d)+(2*(rand()<0.5)-1)*step;
            F=0; CR=1;
        elseif cfg.covarianceProbe && arm==covarianceArm
            anchor=oldX(randi(eliteCount),:);
            localScale=0.05+0.35*(1-progress);
            trial=anchor+localScale*randn(1,dim)*covarianceRoot';
            F=0; CR=1;
            low=trial<lb; high=trial>ub;
            trial(low)=0.5*(oldX(target,low)+lb(low));
            trial(high)=0.5*(oldX(target,high)+ub(high));
        else
            mem=randi(H);
            memoryColumn=1;
            if cfg.strategySpecificMemory, memoryColumn=arm; end
            F=memoryF(mem,memoryColumn)+0.1*tan(pi*(rand()-0.5));
            while F<=0
                F=memoryF(mem,memoryColumn)+0.1*tan(pi*(rand()-0.5));
            end
            F=min(F,1);
            CR=max(0,min(1,memoryCR(mem,memoryColumn)+0.1*randn()));
            if memoryCR(mem,memoryColumn)<0, CR=0; end
            if arm==1
                pb=oldX(randi(pCount),:); r1=pickPopulationIndex(np,target,[]);
                r2=pickDifferenceIndex(np,oldArchive,target,r1,oldX,cfg.rankBiasedDonor);
                mutant=oldX(target,:)+F*(pb-oldX(target,:)+oldX(r1,:)-r2);
            elseif arm==2
                refs=randperm(np,4); refs(refs==target)=[];
                while numel(refs)<3
                    refs=randperm(np,4); refs(refs==target)=[];
                end
                mutant=oldX(refs(1),:)+F*(oldX(refs(2),:)-oldX(refs(3),:));
            else
                % Rank-dependent discoverer/follower moves retain translation
                % invariance and scale every displacement by population data.
                pb=oldX(randi(pCount),:); r1=pickPopulationIndex(np,target,[]);
                r2=pickPopulationIndex(np,target,r1);
                if target<=max(1,round(0.2*np))
                    alpha=0.5+0.5*(1-progress);
                    mutant=oldX(target,:)+alpha*rand()*(pb-oldX(target,:))+F*(oldX(r1,:)-oldX(r2,:));
                else
                    mutant=pb+F*(oldX(r1,:)-oldX(r2,:))+rand()*(oldX(target,:)-oldX(r1,:));
                end
            end
            mask=rand(1,dim)<CR; mask(randi(dim))=true;
            useEigen=~isempty(eigenBasis) && rand()<cfg.eigenvectorCrossoverProbability;
            if useEigen
                parentCoordinates=(oldX(target,:)-eigenCenter)*eigenBasis;
                mutantCoordinates=(mutant-eigenCenter)*eigenBasis;
                trialCoordinates=parentCoordinates;
                trialCoordinates(mask)=mutantCoordinates(mask);
                trial=eigenCenter+trialCoordinates*eigenBasis';
                eigenCrossoverCount=eigenCrossoverCount+1;
            else
                trial=oldX(target,:); trial(mask)=mutant(mask);
            end
            % Parent-bound midpoint repair avoids coordinate clipping piles.
            low=trial<lb; high=trial>ub;
            trial(low)=0.5*(oldX(target,low)+lb(low));
            trial(high)=0.5*(oldX(target,high)+ub(high));
        end
        val=evaluate(trial,arm);
        trialX(ii,:)=trial; trialFit(ii)=val; Fs(ii)=F; CRs(ii)=CR; arms(ii)=arm;
        if val<oldFit(target)
            gains(ii)=oldFit(target)-val;
            rankGain=sum(oldFit>val)-sum(oldFit>oldFit(target));
            reward=1+max(0,rankGain)/max(1,np);
            banditReward=0.5+0.5*max(0,rankGain)/max(1,np-1);
            X(target,:)=trial; fitness(target)=val;
            newArchive(end+1,:)=oldX(target,:); %#ok<AGROW>
            opSuccesses(arm)=opSuccesses(arm)+1;
            if useEigen
                eigenCrossoverSuccesses=eigenCrossoverSuccesses+1;
            end
            if arm<=nAllocatorOps && ~cfg.nonstationaryAllocator
                opReward(arm)=opReward(arm)+reward;
            end
        elseif isRestart
            % Restart immigrants replace only the selected worst members;
            % the historical incumbent remains protected by evaluate().
            X(target,:)=trial; fitness(target)=val;
        end
        if arm<=nAllocatorOps
            if cfg.nonstationaryAllocator
                opCount(1:nAllocatorOps)=cfg.allocatorDecay*opCount(1:nAllocatorOps);
                opReward(1:nAllocatorOps)=cfg.allocatorDecay*opReward(1:nAllocatorOps);
                opCount(arm)=opCount(arm)+1;
                opReward(arm)=opReward(arm)+banditReward;
            else
                opCount(arm)=opCount(arm)+1;
            end
        elseif cfg.coordinateProbe && arm==coordinateArm
            % Preserve coordinate-probe exposure accounting for its UCB log.
            opCount(arm)=opCount(arm)+1;
        end
        opEvaluations(arm)=opEvaluations(arm)+1;
        if nfe>=maxFE, break; end
    end
    if ~isempty(newArchive), archive=[oldArchive;newArchive]; end %#ok<AGROW>
    if ~isempty(archive)
        archive=unique(archive,'rows');
        if size(archive,1)>archiveLimit, archive=archive(randperm(size(archive,1),archiveLimit),:); end
    end
    success=gains>0 & arms<=nStrategyOps;
    if cfg.strategySpecificMemory
        for strategy=1:nStrategyOps
            successForStrategy=success & arms==strategy;
            if ~any(successForStrategy), continue; end
            w=gains(successForStrategy); w=w/sum(w);
            memoryF(memoryAt(strategy),strategy)= ...
                sum(w.*Fs(successForStrategy).^2)/max(eps,sum(w.*Fs(successForStrategy)));
            cr=CRs(successForStrategy);
            if any(cr>0)
                memoryCR(memoryAt(strategy),strategy)= ...
                    sum(w.*cr.^2)/max(eps,sum(w.*cr));
            else
                memoryCR(memoryAt(strategy),strategy)=0;
            end
            memoryAt(strategy)=mod(memoryAt(strategy),H)+1;
        end
    elseif any(success)
        w=gains(success); w=w/sum(w);
        memoryF(memoryAt)=sum(w.*Fs(success).^2)/max(eps,sum(w.*Fs(success)));
        cr=CRs(success);
        if any(cr>0), memoryCR(memoryAt)=sum(w.*cr.^2)/max(eps,sum(w.*cr)); else, memoryCR(memoryAt)=0; end
        memoryAt=mod(memoryAt,H)+1;
    end
    if cfg.linearPopulationReduction && nfe<maxFE
        planned=max(minNP,round(initialNP+(minNP-initialNP)*nfe/maxFE));
        if size(X,1)>planned
            [fitness,ord]=sort(fitness,'ascend'); X=X(ord(1:planned),:); fitness=fitness(1:planned);
            archiveLimit=max(1,round(1.4*planned));
            if size(archive,1)>archiveLimit, archive=archive(randperm(size(archive,1),archiveLimit),:); end
        end
    end
    if bestScore<bestBefore, bestStall=0; else, bestStall=bestStall+1; end
end
curve=history(unique(max(1,min(maxFE,round(linspace(1,maxFE,nPoints))))));
if numel(curve)<nPoints, curve(end+1:nPoints)=bestScore; end
diagnostics=struct('algorithm','ADESS','evaluations',nfe,'generations',generation, ...
    'initialPopulation',initialNP,'finalPopulation',size(X,1),'memoryF',memoryF, ...
    'memoryCR',memoryCR,'operatorNames',{operatorNames},'operatorEvaluations',opEvaluations, ...
    'operatorSuccesses',opSuccesses,'operatorReward',opReward, ...
    'operatorSuccessRates',opSuccesses./max(1,opEvaluations), ...
    'strategySpecificMemory',cfg.strategySpecificMemory, ...
    'nonstationaryAllocator',cfg.nonstationaryAllocator, ...
    'bestStallGenerations',bestStall,'restartEvents',restartEvents, ...
    'restartHistory',restartHistory, ...
    'eigenCrossoverTrials',eigenCrossoverCount, ...
    'eigenCrossoverSuccesses',eigenCrossoverSuccesses, ...
    'eigenCrossoverSuccessRate',eigenCrossoverSuccesses/max(1,eigenCrossoverCount), ...
    'operatorProbabilities',operatorProbabilities(),'options',cfg, ...
    'initializationEvaluations',min(nfe,initialNP*(1+double(cfg.initialOpposition))));

    function value=evaluate(x,arm)
        if nfe>=maxFE, error('ADESS:Budget','Objective evaluation budget exceeded.'); end
        x=min(max(x,lb),ub); value=fobj(x);
        if ~isscalar(value)||~isreal(value)||~isfinite(value), value=realmax; end
        nfe=nfe+1;
        if value<bestScore, bestScore=value; bestPos=x; end
        history(nfe)=bestScore;
    end
    function ix=pickPopulationIndex(n,target,avoid)
        candidates=1:n; candidates(candidates==target)=[];
        if ~isempty(avoid), candidates(candidates==avoid)=[]; end
        ix=candidates(randi(numel(candidates)));
    end
    function r=pickDifferenceIndex(n,arc,target,r1,population,rankBias)
        if ~rankBias
            % Preserve the original uniform population/archive sampling.
            all=[population;arc]; m=size(all,1);
            candidates=1:m;
            candidates(candidates==target | candidates==r1)=[];
            ix=candidates(randi(numel(candidates))); r=all(ix,:);
            return;
        end
        % Keep the population/archive source probability count-proportional.
        % Exclude target/r1 from the live population; archived vectors are
        % separate candidates and remain uniformly sampled.
        candidates=1:n;
        candidates(candidates==target | candidates==r1)=[];
        nPopulation=numel(candidates); nArchive=size(arc,1);
        if nArchive>0 && rand()<nArchive/(nPopulation+nArchive)
            r=arc(randi(nArchive),:);
            return;
        end
        % Exponential rank pressure favors fitter population donors.
        weights=exp(-4*(candidates-1)/max(1,n-1));
        cumulative=cumsum(weights/sum(weights));
        selected=find(rand()<=cumulative,1,'first');
        if isempty(selected), selected=numel(candidates); end
        r=population(candidates(selected),:);
    end
    function p=operatorProbabilities()
        if cfg.nonstationaryAllocator
            count=opCount(1:nAllocatorOps); accumulated=opReward(1:nAllocatorOps);
            total=max(1,sum(opCount)); meanReward=accumulated./max(1,count);
            ucb=meanReward+cfg.ucbExploration*sqrt(log(total+1)./(count+1));
            z=cfg.allocatorTemperature*(ucb-max(ucb)); z=max(-30,z);
            pde=exp(z); pde=pde/sum(pde);
            pde=(1-cfg.allocatorExploration)*pde+cfg.allocatorExploration/nAllocatorOps;
        elseif ~cfg.adaptiveAllocation || nAllocatorOps==1
            pde=ones(1,nAllocatorOps)/nAllocatorOps;
        else
            count=opCount(1:nAllocatorOps); accumulated=opReward(1:nAllocatorOps);
            total=max(1,sum(opCount)); meanReward=accumulated./max(1,count);
            ucb=meanReward+cfg.ucbExploration*sqrt(log(total+1)./(count+1));
            z=6*(ucb-max(ucb)); z=max(-30,z);
            pde=exp(z); pde=pde/sum(pde);
        end
        if cfg.coordinateProbe
            p=[pde*(1-max(0,min(0.2,cfg.localProbeProbability))), ...
                max(0,min(0.2,cfg.localProbeProbability))];
        else
            p=pde;
        end
    end
    function arm=chooseArm(p)
        c=cumsum(p); arm=find(rand()<=c,1,'first');
        if isempty(arm), arm=numel(p); end
    end
end
