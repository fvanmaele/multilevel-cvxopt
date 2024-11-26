
# Setup -------------------------------------------------------------------

label = 'bone'
#label = 'phantom'
#label = 'vessel'
d_fine = 1024
#d_fine = 2048
#d_fine = 512

library(readr)
GD_Wolfe<- read_csv(sprintf('unconstrained_GD_Wolfe_N%d_%s.csv',d_fine,label))
LBFGS    <- read_csv(sprintf('unconstrained_LBFGS_m10_N%d_%s.csv',d_fine,label))
#LBFGS <- read_csv(sprintf('unconstrained_LBFGS_m3_N%d_%s.csv',d_fine,label))
#MG_LBFGS <- read_csv(sprintf('unconstrained_MG_LBFGS_N%d_%s.csv',d_fine,label))
MG_Wolfe <- read_csv(sprintf('unconstrained_MG_Wolfe_N%d_%s.csv',d_fine,label))

library(dplyr)
unconstr <- rbind(GD_Wolfe,LBFGS,MG_Wolfe) %>% group_by(label)

library(ggplot2)
MG_Wolfe_coarse <- MG_Wolfe %>% filter(coarse == 1)

legend_x = 0.91
#legend_x = 0.71
legend_y = 0.85
#legend_y = 0.65


# Plots -------------------------------------------------------------------


# 1. function value
plot_unconstr_fvalue <- unconstr %>% ggplot(aes(x=k,y=fk)) + geom_line(aes(color=label)) + 
  scale_y_log10() + labs(color="Method") +
  geom_point(data=MG_Wolfe_coarse,aes(x=k,y=fk),shape=23,size=1,color='black') + 
  theme_bw() + theme(legend.position=c(legend_x,legend_y))
plot(plot_unconstr_fvalue)

# 2. gradient norm (inf)
plot_unconstr_gnorm <- unconstr %>% ggplot(aes(x=k,y=gk_norm)) + geom_line(aes(color=label)) + 
  scale_y_log10() + labs(color="Method") +
  geom_point(data=MG_Wolfe_coarse,aes(x=k,y=gk_norm),shape=23,size=1,color='black') + 
  theme_bw() + theme(legend.position=c(legend_x,legend_y)) 
plot(plot_unconstr_gnorm)

# 3. recovery error (fre)
plot_unconstr_fre <- unconstr %>% ggplot(aes(x=k,y=xk_fre)) + geom_line(aes(color=label)) + 
  scale_y_log10() + labs(color="Method") +
  geom_point(data=MG_Wolfe_coarse,aes(x=k,y=xk_fre),shape=23,size=1,color='black') + 
  theme_bw() + theme(legend.position=c(legend_x,legend_y)) 
plot(plot_unconstr_fre)

# 4. step size (multigrid)
#MG_LBFGS %>% ggplot(aes(x=k,y=alpha)) + geom_point(aes(color=as.factor(coarse))) + scale_y_log10()
plot_unconstr_step <- MG_Wolfe %>% ggplot(aes(x=k,y=alpha,fill=as.factor(!coarse))) + geom_point(shape=23,size=2) + 
  scale_y_log10() + labs(fill="Correction") + scale_fill_discrete(labels=c("coarse","fine")) + 
  theme_bw() + theme(legend.position=c(legend_x,legend_y)) 
plot(plot_unconstr_step)

# 5. cpu time (fre)
plot_unconstr_cpu <- unconstr %>% ggplot(aes(x=time_elapsed,y=xk_fre)) + geom_line(aes(color=label)) + 
  scale_y_log10() + labs(color="Method") +
  geom_point(data=MG_Wolfe_coarse,aes(x=time_elapsed,y=xk_fre),shape=23,size=1,color='black') + 
  theme_bw() + theme(legend.position=c(legend_x,legend_y)) 
plot(plot_unconstr_cpu)
