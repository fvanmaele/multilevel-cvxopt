library(readr)
GD_Armijo <- read_csv('constrained_GD_Armijo_N2048.csv')
LBFGSB    <- read_csv('constrained_LBFGSB_N2048.csv')
MG_Armijo <- read_csv('constrained_MG_Armijo_N2048.csv')
#GD_Armijo <- read_csv('constrained_GD_Armijo_N512_vessel.csv')
#LBFGSB    <- read_csv('constrained_LBFGSB_N512_vessel.csv')
#MG_Armijo <- read_csv('constrained_MG_Armijo_N512_vessel.csv')

library(dplyr)
constr <- rbind(GD_Armijo,LBFGSB,MG_Armijo) %>% 
  group_by(label) %>% 
  mutate(coarse = as.logical(coarse)) %>% 
  mutate(coarse = ifelse(coarse, 'coarse', 'fine'))

library(ggplot2)
MG_Armijo_coarse <- MG_Armijo %>% filter(coarse == 1)

MG_Armijo %>% ggplot(aes(x=k,y=fk)) + geom_line() + scale_y_log10() + 
  geom_point(data=MG_Armijo_coarse,aes(x=k,y=fk))

# 1. function value
constr %>% ggplot(aes(x=k,y=fk)) + geom_line(aes(color=label)) + 
  scale_y_log10() + labs(color="Method") + 
  geom_point(data=MG_Armijo_coarse,aes(x=k,y=fk),size=2)

# 2. gradient norm (inf)
constr %>% ggplot(aes(x=k,y=gk_norm)) + geom_line(aes(color=label)) + 
  scale_y_log10() + xlim(0,20) + labs(color="Method") +
  geom_point(data=MG_Armijo_coarse,aes(x=k,y=gk_norm),size=2)

# 3. recovery error (fre)
constr %>% ggplot(aes(x=k,y=xk_fre)) + geom_line(aes(color=label)) + 
  scale_y_log10() + labs(color="Method") +
  geom_point(data=MG_Armijo_coarse,aes(x=k,y=xk_fre),size=2)

# 4. step size (multigrid)
MG_Armijo %>% ggplot(aes(x=k,y=alpha,fill=as.factor(coarse))) + geom_point(shape=23,size=2) + 
  scale_y_log10() + labs(fill="Correction") + scale_fill_discrete(labels=c("coarse","fine"))

# 5. cpu time (fre)
constr %>% ggplot(aes(x=time_elapsed,y=xk_fre)) + geom_line(aes(color=label)) + 
  scale_y_log10() + labs(color="Method") +
  geom_point(data=MG_Armijo_coarse,aes(x=time_elapsed,y=xk_fre),size=2)
