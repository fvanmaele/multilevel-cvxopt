
# Setup -------------------------------------------------------------------

label = 'bone'
#label = 'phantom'
#label = 'vessel'
d_fine = 1024
#d_fine = 2048
#d_fine = 512

library(readr)
GD    <- read_csv(sprintf('unconstrained_GD_Wolfe_N%d_%s.csv',d_fine,label))
LBFGS <- read_csv(sprintf('unconstrained_LBFGS_m3_N%d_%s.csv',d_fine,label))
#LBFGS <- read_csv(sprintf('unconstrained_LBFGS_m3_N%d_%s.csv',d_fine,label))
#MG_LBFGS <- read_csv(sprintf('unconstrained_MG_LBFGS_N%d_%s.csv',d_fine,label))
MG_Geom2 <- read_csv(sprintf('unconstrained_MG_Geom_lvl2_N%d_%s.csv',d_fine,label))
MG_Geom6 <- read_csv(sprintf('unconstrained_MG_Geom_lvl6_N%d_%s.csv',d_fine,label))
MG_Alg2  <- read_csv(sprintf('unconstrained_MG_Alg_lvl2_N%d_%s.csv',d_fine,label))
MG_Alg6  <- read_csv(sprintf('unconstrained_MG_Alg_lvl6_N%d_%s.csv',d_fine,label))

library(dplyr)
unconstr <- rbind(GD,LBFGS,MG_Geom2,MG_Geom6,MG_Alg2) %>% group_by(label)
unconstr_mg <- rbind(MG_Geom2,MG_Geom6,MG_Alg2) %>% group_by(label)
unconstr_og <- rbind(GD,LBFGS) %>% group_by(label)


library(ggplot2)
MG_Geom2_coarse <- MG_Geom2 %>% filter(coarse == 1)
MG_Geom2_label <- MG_Geom2[["label"]][1];

MG_Geom6_coarse <- MG_Geom6 %>% filter(coarse == 1)
MG_Geom6_label <- MG_Geom6[["label"]][1];

MG_Alg2_coarse <- MG_Alg2 %>% filter(coarse == 1)
MG_Alg2_label <- MG_Alg2[["label"]][1];

MG_Alg6_coarse <- MG_Alg6 %>% filter(coarse == 1)
MG_Alg6_label <- MG_Alg6[["label"]][1];

legend_x = 0.91
#legend_x = 0.71
legend_y = 0.85
#legend_y = 0.65


# Plots -------------------------------------------------------------------

library(scales)
pixels = d_fine^2
def_colors = hue_pal()(6)
# unconstr_colors = list("GD" = def_colors[1], "LBFGS" = def_colors[2], 
#                   "MG_Geom2" = def_colors[3], "MG_Geom6" = def_colors[4], 
#                   "MG_Alg2" = def_colors[5], "MG_Alg6" = def_colors[6])
unconstr_colors <- as.list(setNames(hue_pal()(5),unconstr[["label"]] %>% unique()))

# 1. relative function value (relobj)
plot_unconstr_fvalue <- unconstr %>% ggplot(aes(x=k,y=fk/pixels)) + 
  xlab("iterations") + ylab("relative function value") + 
  geom_line(data=unconstr_mg, aes(color=as.factor(label)),size=0.9) +
  geom_line(data=unconstr_og, aes(color=as.factor(label)),linetype="dashed",size=0.9) +
  scale_color_manual(values=unlist(unconstr_colors)) +
  scale_y_log10(breaks = trans_breaks("log10", function(x) 10^x),
                labels = trans_format("log10", math_format(10^.x))) + labs(color="Method") +
  geom_point(data=MG_Geom2_coarse,aes(x=k,y=fk/pixels),shape=16,size=2) +
  geom_point(data=MG_Geom6_coarse,aes(x=k,y=fk/pixels),shape=16,size=2) +
  geom_point(data=MG_Alg2_coarse, aes(x=k,y=fk/pixels),shape=16,size=2) +
  theme_bw() + theme(legend.position=c(legend_x,legend_y))
plot(plot_unconstr_fvalue)

# 2. gradient norm (inf)
plot_unconstr_gnorm <- unconstr %>% ggplot(aes(x=k,y=gk_norm)) +
  xlab("iterations") + ylab("gradient norm") +
  geom_line(data=unconstr_mg, aes(color=as.factor(label)),size=0.9) +
  geom_line(data=unconstr_og, aes(color=as.factor(label)),linetype="dashed",size=0.9) +
  scale_color_manual(values=unlist(unconstr_colors)) +
  scale_y_log10(breaks = trans_breaks("log10", function(x) 10^x),
                labels = trans_format("log10", math_format(10^.x))) + labs(color="Method") +
  geom_point(data=MG_Geom2_coarse,aes(x=k,y=gk_norm),shape=16,size=2) +
  geom_point(data=MG_Geom6_coarse,aes(x=k,y=gk_norm),shape=16,size=2) +
  geom_point(data=MG_Alg2_coarse, aes(x=k,y=gk_norm),shape=16,size=2) + 
  theme_bw() + theme(legend.position=c(legend_x,legend_y)) 
plot(plot_unconstr_gnorm)

# 3. recovery error (fre)
plot_unconstr_fre <- unconstr %>% ggplot(aes(x=k,y=xk_fre)) +
  xlab("iterations") + ylab("forward relative error") +
  geom_line(data=unconstr_mg, aes(color=as.factor(label)),size=0.9) +
  geom_line(data=unconstr_og, aes(color=as.factor(label)),linetype="dashed",size=0.9) +
  scale_color_manual(values=unlist(unconstr_colors)) +
  scale_y_log10(breaks = trans_breaks("log10", function(x) 10^x),
                labels = trans_format("log10", math_format(10^.x))) + labs(color="Method") +
  geom_point(data=MG_Geom2_coarse,aes(x=k,y=xk_fre),shape=16,size=2) + 
  geom_point(data=MG_Geom6_coarse,aes(x=k,y=xk_fre),shape=16,size=2) +
  geom_point(data=MG_Alg2_coarse, aes(x=k,y=xk_fre),shape=16,size=2) +
  theme_bw() + theme(legend.position=c(legend_x,legend_y)) 
plot(plot_unconstr_fre)

# 4. step size (multigrid)
#MG_LBFGS %>% ggplot(aes(x=k,y=alpha)) + geom_point(aes(color=as.factor(coarse))) + scale_y_log10()
plot_unconstr_step <- NEMO_Wolfe %>% ggplot(aes(x=k,y=alpha,fill=as.factor(!coarse))) + geom_point(shape=23,size=2) + 
  scale_y_log10() + labs(fill="Correction") + scale_fill_discrete(labels=c("coarse","fine")) + 
  theme_bw() + theme(legend.position=c(legend_x,legend_y)) 
plot(plot_unconstr_step)

# 5. cpu time (fre)
plot_unconstr_cpu <- unconstr %>% ggplot(aes(x=time_elapsed,y=fk/pixels)) +
  xlab("CPU time (s)") + ylab("relative function value") +
  geom_line(data=unconstr_mg, aes(color=as.factor(label)),size=0.9) +
#  geom_line(data=unconstr_og  %>% filter (label != "LBFGS"), aes(color=as.factor(label)),linetype="dashed",size=0.9) +
  scale_color_manual(values=unlist(unconstr_colors)) +
  scale_y_log10(breaks = trans_breaks("log10", function(x) 10^x),
                labels = trans_format("log10", math_format(10^.x))) + labs(color="Method") +
  geom_point(data=MG_Geom2_coarse,aes(x=time_elapsed,y=fk/pixels),shape=16,size=2) +
  geom_point(data=MG_Geom6_coarse,aes(x=time_elapsed,y=fk/pixels),shape=16,size=2) +
  geom_point(data=MG_Alg2_coarse, aes(x=time_elapsed,y=fk/pixels),shape=16,size=2) +
  theme_bw() + theme(legend.position=c(legend_x,legend_y)) 
plot(plot_unconstr_cpu)
