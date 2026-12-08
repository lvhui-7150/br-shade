function [lb, ub, dim, fpen, fraw, gfun, kap, bknown, xnames] = eng_problem(name, beta)
%ENG_PROBLEM Classical constrained engineering design problems.
%
%   [lb,ub,dim,fpen,fraw,gfun,kap,bknown,xnames] = eng_problem(name, beta)
%
%   name : 'pv'  pressure vessel design
%          'wb'  welded beam design
%          'sp'  tension/compression spring design
%          'sr'  speed reducer design
%   beta : penalty weight of the static penalty used by every algorithm
%
%   The constraints are normalised by their magnitude at the centre of the
%   design box, kap_i = max(1, |g_i(x_c)|), and the penalised objective is
%       fpen(x) = fraw(x) + beta * sum_i ( max(0, g_i(x)) / kap_i )^2 .
%   All constraints are stated in the form g_i(x) <= 0.  The returned design
%   is always re-evaluated with the unpenalised fraw and gfun so that the
%   feasibility rates reported in the paper are measured in the original
%   formulation.

if nargin < 2 || isempty(beta), beta = 1e6; end

switch lower(name)
    % ------------------------------------------------------------------
    case 'pv'      % pressure vessel design (Kannan & Kramer 1994)
        dim  = 4;
        lb   = [0.0625, 0.0625, 10, 10];
        ub   = [99,     99,     200, 200];
        xnames = {'T_s','T_h','R','L'};
        fraw = @(x) 0.6224*x(1)*x(3)*x(4) + 1.7781*x(2)*x(3)^2 ...
                    + 3.1661*x(1)^2*x(4) + 19.84*x(1)^2*x(3);
        gfun = @(x) [ -x(1) + 0.0193*x(3);
                      -x(2) + 0.00954*x(3);
                      -pi*x(3)^2*x(4) - (4/3)*pi*x(3)^3 + 1296000;
                       x(4) - 240 ];
        bknown = 5885.3328;

    % ------------------------------------------------------------------
    case 'wb'      % welded beam design (Coello Coello 2000)
        dim  = 4;
        lb   = [0.1, 0.1, 0.1, 0.1];
        ub   = [2.0, 10,  10,  10];
        xnames = {'h','l','t','b'};
        P = 6000; L = 14; E = 30e6; G = 12e6;
        fraw = @(x) 1.10471*x(1)^2*x(2) + 0.04811*x(3)*x(4)*(14 + x(2));
        gfun = @(x) wb_cons(x, P, L, E, G);
        bknown = 1.724852;

    % ------------------------------------------------------------------
    case 'sp'      % tension/compression spring design (Arora 1989)
        dim  = 3;
        lb   = [0.05, 0.25, 2.0];
        ub   = [2.00, 1.30, 15.0];
        xnames = {'d','D','N'};
        fraw = @(x) (x(3) + 2)*x(2)*x(1)^2;
        gfun = @(x) [ 1 - x(2)^3*x(3)/(71785*x(1)^4);
                      (4*x(2)^2 - x(1)*x(2))/(12566*(x(2)*x(1)^3 - x(1)^4)) ...
                          + 1/(5108*x(1)^2) - 1;
                      1 - 140.45*x(1)/(x(2)^2*x(3));
                      (x(1) + x(2))/1.5 - 1 ];
        bknown = 0.0126652;

    % ------------------------------------------------------------------
    case 'sr'      % speed reducer design (Sandgren 1990)
        dim  = 7;
        lb   = [2.6, 0.7, 17, 7.3, 7.3, 2.9, 5.0];
        ub   = [3.6, 0.8, 28, 8.3, 8.3, 3.9, 5.5];
        xnames = {'b','m','z','l_1','l_2','d_1','d_2'};
        fraw = @(x) 0.7854*x(1)*x(2)^2*(3.3333*x(3)^2 + 14.9334*x(3) - 43.0934) ...
                    - 1.508*x(1)*(x(6)^2 + x(7)^2) ...
                    + 7.4777*(x(6)^3 + x(7)^3) ...
                    + 0.7854*(x(4)*x(6)^2 + x(5)*x(7)^2);
        gfun = @(x) [ 27/(x(1)*x(2)^2*x(3)) - 1;
                      397.5/(x(1)*x(2)^2*x(3)^2) - 1;
                      1.93*x(4)^3/(x(2)*x(3)*x(6)^4) - 1;
                      1.93*x(5)^3/(x(2)*x(3)*x(7)^4) - 1;
                      sqrt((745*x(4)/(x(2)*x(3)))^2 + 16.9e6)/(110*x(6)^3) - 1;
                      sqrt((745*x(5)/(x(2)*x(3)))^2 + 157.5e6)/(85*x(7)^3) - 1;
                      x(2)*x(3)/40 - 1;
                      5*x(2)/x(1) - 1;
                      x(1)/(12*x(2)) - 1;
                      (1.5*x(6) + 1.9)/x(4) - 1;
                      (1.1*x(7) + 1.9)/x(5) - 1 ];
        bknown = 2994.471;

    otherwise
        error('eng_problem: unknown problem %s', name);
end

xc   = (lb(:)' + ub(:)')/2;
g0   = gfun(xc);
kap  = max(1, abs(g0(:)'));
fpen = @(x) fraw(x) + beta*sum((max(0, gfun(x)')./kap).^2);
end

% ======================================================================
function g = wb_cons(x, P, L, E, G)
h = x(1); l = x(2); t = x(3); b = x(4);
tau1 = P/(sqrt(2)*h*l);
M    = P*(L + l/2);
R    = sqrt(l^2/4 + ((h + t)/2)^2);
J    = 2*sqrt(2)*h*l*(l^2/12 + ((h + t)/2)^2);
tau2 = M*R/J;
tau  = sqrt(tau1^2 + tau1*tau2*l/R + tau2^2);
sig  = 6*P*L/(b*t^2);
del  = 4*P*L^3/(E*t^3*b);
Pc   = 4.013*E*sqrt(t^2*b^6/36)/L^2*(1 - t/(2*L)*sqrt(E/(4*G)));
g = [ tau  - 13600;
      sig  - 30000;
      h    - b;
      0.10471*h^2 + 0.04811*t*b*(14 + l) - 5;
      0.125 - h;
      del  - 0.25;
      P    - Pc ];
end
