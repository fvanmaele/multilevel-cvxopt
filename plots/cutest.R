# Load data from unconstrained experiments
library(readr)
setwd("~/Seafile/Master/thesis-experiments")
data <- read_csv('results_cutest.csv')

# Remove problems where no stationary point was found (by all methods?)
library(dplyr)
data2 <- data %>% 
    group_by(Problem) %>% 
    filter(f_grad < 1.0) %>% 
    filter(length(Method) == 11) %>% 
    ungroup()

# Plot results
library(ggplot2)
keys2 <- c("NewtonArmijo", "NewtonWolfe")
ggplot(data2 %>% filter(Method %in% keys2), aes(x = Problem, y = f_grad, fill = Method)) + 
    geom_point(aes(color = Method)) + coord_flip() + scale_y_log10() + theme_bw()

keys3 <- c("GDArmijo", "GDWolfe")
ggplot(data2 %>% filter(Method %in% keys3), aes(x = Problem, y = f_grad, fill = Method)) + 
    geom_point(aes(color = Method)) + coord_flip() + scale_y_log10() + theme_bw()
