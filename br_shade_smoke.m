function br_shade_smoke
%BR_SHADE_SMOKE Check budget use, bounds, and seeded reproducibility.

dim = 6;
lb = -5;
ub = 5;
budget = 400;
nPoints = 21;
shift = linspace(-2,2,dim);
fobj = @(x) sum((x-shift).^2);
seed = 2026120801;

rng(seed,'twister');
[x1,f1,c1,nfe1,info1] = BR_SHADE(30,budget,lb,ub,dim,fobj,nPoints);
rng(seed,'twister');
[x2,f2,c2,nfe2,info2] = BR_SHADE(30,budget,lb,ub,dim,fobj,nPoints);

assert(nfe1 == budget && nfe2 == budget, 'The FE budget was not met exactly.');
assert(all(x1 >= lb) && all(x1 <= ub), 'The returned point is outside the bounds.');
assert(isscalar(f1) && abs(fobj(x1)-f1) <= 1e-12*max(1,abs(f1)), ...
    'The returned score does not match the returned point.');
assert(all(diff(c1) <= 1e-12), 'The best-so-far curve is not monotone.');
assert(isequal(x1,x2) && isequal(f1,f2) && isequal(c1,c2) && nfe1 == nfe2, ...
    'Repeated runs with the same seed did not match.');
assert(strcmp(info1.algorithm,'BR-SHADE') && ...
    strcmp(info1.configuration,'S0_P8_U070') && ...
    strcmp(info2.configuration,'S0_P8_U070'), ...
    'The reported algorithm configuration is incorrect.');

fprintf('BR-SHADE smoke test passed: %d/%d evaluations, deterministic seed %d.\n', ...
    nfe1,budget,seed);
end
