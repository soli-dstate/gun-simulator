"""What the editor knows about each field: its range in display units, whether it spans decades, one line of help."""

SECTIONS = [{'id': 'barrel',
  'group': 'Gun',
  'title': 'Barrel',
  'blurb': 'Bore, length and chamber. The outside diameters only change the 3D model.'},
 {'id': 'case',
  'group': 'Gun',
  'title': 'Cartridge case',
  'blurb': 'The case is measured from its head. Watch the 3D preview and the capacity readout as you go.'},
 {'id': 'projectile',
  'group': 'Gun',
  'title': 'Projectile',
  'blurb': 'Mass and engraving drive the ballistics; the shape is used by the 3D model.'},
 {'id': 'propellant',
  'group': 'Gun',
  'title': 'Propellant',
  'blurb': 'How much powder, how energetic, and how fast it burns.'},
 {'id': 'ignition',
  'group': 'Gun',
  'title': 'Ignition',
  'blurb': "The primer's kick that starts the burn. The flash and ignition temperature only matter with the "
           'two-phase grain bed (Advanced › Solver).'},
 {'id': 'action',
  'group': 'Gun',
  'title': 'Action and recoil',
  'blurb': 'How the gun reloads, and the masses that set how it recoils. Blank values are worked out from the '
           'cartridge.'},
 {'id': 'trigger',
  'group': 'Gun',
  'title': 'Trigger',
  'blurb': 'What the trigger does (single action, double action, double action only, or a striker) and how fast the '
           "shooter works it. Semi fires each shot with a pull of its own; auto lets an automatic's burst run."},
 {'id': 'feed',
  'group': 'Gun',
  'title': 'Feed',
  'blurb': 'The magazine or belt: its rounds, its spring and the angle it feeds them at. The range counts the rounds '
           'from shot to shot.'},
 {'id': 'muzzle_device',
  'group': 'Gun',
  'title': 'Muzzle device',
  'blurb': 'A brake, suppressor or flash hider on the muzzle, solved in 2D. It changes the recoil, the muzzle blast, '
           'the flash and the back-pressure on the bore (and so the gas port).'},
 {'id': 'appearance',
  'group': 'Gun',
  'title': 'Appearance',
  'blurb': 'How the 3D view dresses the gun. The solvers ignore it.'},
 {'id': 'shooter',
  'group': 'Gun',
  'title': 'Shooter',
  'blurb': "What holds the gun: a shoulder (spring and damper), nothing at all (free recoil), or a mount's recoil "
           'system.'},
 {'id': 'mount',
  'group': 'Gun',
  'title': 'Mount',
  'blurb': 'The recoil system of a gun on a mount (Shooter › Hold = mount): springs, a recuperator, a hydraulic '
           "buffer and the cradle's friction, and the elevation gear. Every element is off at 0."},
 {'id': 'sound:listener',
  'group': 'Sound',
  'title': 'Listener',
  'blurb': "Where the shot is heard from. Changes re-synthesise the last shot's sound."},
 {'id': 'sound:atmosphere', 'group': 'Sound', 'title': 'Air', 'blurb': 'The air the sound travels through.'},
 {'id': 'solver',
  'group': 'Advanced',
  'title': 'Solver',
  'blurb': 'Resolution and limits of the interior-ballistics solvers.'},
 {'id': 'sound:model',
  'group': 'Advanced',
  'title': 'Sound model',
  'blurb': 'Resolution of the muzzle-blast solver and the audio.'}]

META = {'barrel.bore_diameter': {'min': 4,
                          'max': 460,
                          'log': True,
                          'help': 'Diameter of the bore; the projectile has the same diameter.'},
 'barrel.travel': {'min': 50,
                   'max': 30000,
                   'log': True,
                   'help': 'How far the projectile moves from where it is seated to the muzzle.'},
 'barrel.chamber_shape': {'help': 'Cylinder: a bore-wide cylinder of the chamber volume. Case: the real inside of '
                                  'the case, shoulder and neck included (the chamber volume is then ignored).'},
 'barrel.chamber_volume': {'min': 0.2,
                           'max': 600000,
                           'log': True,
                           'help': "Space behind the seated projectile. Should match the case's powder space."},
 'barrel.breech_diameter': {'min': 12, 'max': 1500, 'log': True, 'help': 'Outside of the barrel over the chamber.'},
 'barrel.muzzle_diameter': {'min': 6,
                            'max': 1000,
                            'log': True,
                            'help': 'Outside of the barrel at the muzzle (it tapers in between).'},
 'barrel.twist': {'min': -20,
                  'max': 30,
                  'step': 0.1,
                  'help': 'Travel for one turn of the rifling, e.g. 11 for 1:11". Faster twist (smaller) spins the '
                          'projectile harder and steadies longer bullets. Negative is a left-hand twist, 0 a smooth '
                          'bore.'},
 'barrel.groove_depth': {'min': 0,
                         'max': 0.5,
                         'step': 0.005,
                         'help': 'How far the lands stand up from the grooves. Sets how long the forcing cone takes '
                                 'to engrave the projectile.'},
 'barrel.freebore': {'min': 0,
                     'max': 10,
                     'step': 0.05,
                     'help': 'How far the projectile moves before it meets the rifling (jump plus freebore). More '
                             'freebore lets pressure build into more volume before engraving, lowering the peak.'},
 'barrel.leade_angle': {'min': 0.5,
                        'max': 10,
                        'step': 0.05,
                        'help': 'Half-angle of the forcing cone where the lands start. Shallower engraves over a '
                                'longer distance.'},
 'barrel.evacuator_position': {'min': 0,
                               'max': 30000,
                               'help': 'Bore evacuator: where its nozzles are, as projectile travel from the seat; 0 '
                                       "for none. The shot's gas charges the reservoir through them, and it then "
                                       'blows back out towards the muzzle, drawing the fumes out of the bore before '
                                       'the breech opens.'},
 'barrel.evacuator_volume': {'min': 1,
                             'max': 500,
                             'log': True,
                             'step': 0.1,
                             'help': "The evacuator's reservoir round the barrel. Bigger blows for longer at a lower "
                                     'pressure.'},
 'barrel.evacuator_nozzles': {'min': 1,
                              'max': 24,
                              'step': 1,
                              'help': 'Nozzles between the bore and the reservoir, round the barrel.'},
 'barrel.evacuator_nozzle_diameter': {'min': 2,
                                      'max': 60,
                                      'step': 0.1,
                                      'help': 'Bore of each nozzle. Bigger charges it faster and empties it sooner.'},
 'barrel.evacuator_angle': {'min': 0,
                            'max': 80,
                            'step': 1,
                            'help': 'How far the nozzles lean from the bore axis towards the muzzle: only the '
                                    'forward part of their jets pumps the bore.'},
 'barrel.cylinder_gap': {'min': 0,
                         'max': 0.5,
                         'step': 0.005,
                         'help': "Revolver: the gap between the cylinder's front face and the barrel. Once the "
                                 "bullet's base is out of the cylinder, gas escapes through it all round: a little "
                                 "velocity lost, and a blast of its own beside the shooter's hands. 0 for none."},
 'barrel.cylinder_length': {'min': 20,
                            'max': 80,
                            'step': 0.1,
                            'optional': True,
                            'help': 'Revolver: the cylinder from the case head to its front face, where the gap '
                                    'opens. The bullet may not stand out of it. Blank: the overall length plus 1 '
                                    'mm.'},
 'ignition.strike_energy': {'min': 20,
                            'max': 500,
                            'step': 1,
                            'help': 'What the hammer or striker has to hit the primer with to fire it. A rifle '
                                    "primer's harder cup needs about 150 mJ; a pistol primer's 60 to 80. Less is a "
                                    'light strike.'},
 'case.length': {'min': 15, 'max': 3000, 'log': True, 'help': 'Head to mouth.'},
 'case.overall_length': {'min': 20,
                         'max': 4500,
                         'log': True,
                         'help': 'Head to projectile tip: sets how deep the projectile is seated.'},
 'case.rim_diameter': {'min': 5, 'max': 700, 'log': True, 'help': 'The rim the extractor grips.'},
 'case.rim_thickness': {'min': 0.5, 'max': 60, 'log': True, 'help': 'Thickness of the rim.'},
 'case.groove_diameter': {'min': 4,
                          'max': 700,
                          'log': True,
                          'help': 'Extractor groove. Make it at least the base diameter for a rimmed case.'},
 'case.groove_width': {'min': 0.2, 'max': 40, 'log': True, 'help': 'Width of the extractor groove.'},
 'case.base_diameter': {'min': 5, 'max': 700, 'log': True, 'help': 'Body just above the groove.'},
 'case.shoulder_diameter': {'min': 5,
                            'max': 700,
                            'log': True,
                            'help': 'Body at the shoulder (the body tapers to it from the base).'},
 'case.shoulder_position': {'min': 5, 'max': 3000, 'log': True, 'help': 'Head to where the shoulder starts.'},
 'case.shoulder_angle': {'min': 5,
                         'max': 60,
                         'help': 'Steepness of the shoulder, measured from the cross-section plane.'},
 'case.neck_wall': {'min': 0.1, 'max': 30, 'log': True, 'step': 0.01, 'help': 'Brass thickness at the neck.'},
 'case.body_wall': {'min': 0.1,
                    'max': 30,
                    'log': True,
                    'step': 0.01,
                    'help': 'Brass thickness near the shoulder; it thickens towards the head.'},
 'case.head_thickness': {'min': 1, 'max': 150, 'log': True, 'help': 'Solid web at the base of the case.'},
 'case.primer_diameter': {'min': 3, 'max': 60, 'log': True, 'help': 'Primer pocket diameter.'},
 'case.primer_depth': {'min': 1, 'max': 60, 'log': True, 'help': 'Primer pocket depth.'},
 'case.material': {'help': "The case's metal (or a combustible case's stub base): brass, or steel. Sets its mass."},
 'case.combustible': {'help': 'A felted nitrocellulose body that burns with the charge (count its mass in the '
                              'charge), on a metal stub base: only the stub is extracted after the shot.'},
 'case.stub_length': {'min': 5,
                      'max': 600,
                      'log': True,
                      'optional': True,
                      'help': 'Combustible case: how far the metal stub base reaches up from the head. Blank: the '
                              'head thickness plus a fifth of the base diameter.'},
 'projectile.type': {'help': 'bullet: a full-calibre projectile spun by the rifling (a bullet, or a shell). apfsds: '
                             'a fin-stabilised long rod in a sabot that fills the bore and falls away at the muzzle; '
                             'the gas drives the whole package, then the rod flies on alone. apds: a spin-stabilised '
                             'core in a discarding sabot (no fins). finned: full calibre on a tail boom with fins '
                             '(HEAT-FS), the boom reaching back into the charge.'},
 'projectile.construction': {'help': 'How it behaves in a target: whether it expands (and how far, from what impact '
                                     'speed), yaws, fragments or explodes. Blank: worked out from the shape and '
                                     'fills (a hollow point is a JHP, an exposed core a soft point, an explosive '
                                     'with a fuze a shell).'},
 'projectile.jacket_material': {'help': 'The jacket over the core (gilding metal, copper, copper-washed steel as in '
                                        "Russian bimetal jackets, brass, a polymer coat), or a shell's body (steel). "
                                        "Sets the jacket's weight, colour and what a shell's body breaks into."},
 'projectile.insert_material': {'help': 'A penetrator inside the core: hardened steel (M2 AP, 7N10), tungsten '
                                        'carbide (M993, Raufoss), tungsten alloy (APCR), titanium, depleted uranium '
                                        '(burns behind the armour). It is what goes through steel; the jacket and '
                                        'the rest of the core strip off.'},
 'projectile.insert_length': {'min': 0,
                              'max': 1500,
                              'help': "The penetrator's length, its point included. 0: 60 % of the room the fills "
                                      'leave.'},
 'projectile.insert_diameter': {'min': 0,
                                'max': 100,
                                'step': 0.01,
                                'help': "The penetrator's diameter. 0: 72 % of the cavity there. A slimmer one goes "
                                        'deeper for its weight.'},
 'projectile.insert_position': {'min': 0,
                                'max': 1500,
                                'help': "Its rear end from the cavity's floor. 0: up front, just behind the fills "
                                        "(M855's steel tip ahead of lead)."},
 'projectile.filler': {'help': 'What fills the projectile: high explosive (TNT, Comp B, Comp A-4, PETN, octol, '
                               'LX-14, PE4 for HESH, A-IX-2 for HEI, explosive D for APHE...), an incendiary (IM-11, '
                               'zirconium, magnesium, thermite, white phosphorus), a flash charge, an inert practice '
                               "fill, or a metal. Explosive goes off when the fuze fires: blast, and the body's "
                               'fragments.'},
 'projectile.filler_length': {'min': 0,
                              'max': 1500,
                              'help': 'How long a slug of it. 0: all the room the tip filler and the penetrator '
                                      "leave (a shell's whole cavity). With a shaped-charge liner: the explosive "
                                      'behind the cone (0 = half the cavity).'},
 'projectile.filler_position': {'min': 0,
                                'max': 1500,
                                'help': "Its rear end from the cavity's floor. 0: up front, behind the tip filler "
                                        "(an APHE's small cavity sits further back)."},
 'projectile.tip_filler': {'help': 'What is in the nose: an incendiary that flashes on impact (API, Raufoss), lead, '
                                   "or polymer: a polymer tip in the jacket's mouth (it drives the bullet open, and "
                                   'sharpens the nose).'},
 'projectile.tip_filler_length': {'min': 0,
                                  'max': 500,
                                  'help': 'How far back the tip filler reaches. 0: 0.6 bores (a polymer tip: a third '
                                          'of a bore).'},
 'projectile.tracer': {'help': 'A tracer composition pressed into a cavity in the base, lit by the propellant gas: '
                               'red (strontium), green (barium, Eastern bloc), white, orange, or dim (seen only '
                               'through night vision). It burns down its length at a few mm a second, lightening the '
                               'projectile and filling its wake (a little less drag) as it goes.'},
 'projectile.tracer_length': {'min': 0,
                              'max': 300,
                              'help': 'Length of the tracer composition: with its burn rate, how long it burns '
                                      '(about 4.5 mm a second). 0: 1.5 bores.'},
 'projectile.liner_material': {'help': 'A shaped charge (HEAT): a cone of metal in front of the explosive, which the '
                                       'detonation collapses into a jet. Copper is the usual; molybdenum makes a '
                                       'fast jet; tantalum a heavy one that breaks up sooner; aluminium is for '
                                       "concrete. The jet's reach doesn't depend on the impact speed."},
 'projectile.liner_angle': {'min': 10,
                            'max': 70,
                            'step': 1,
                            'help': "The cone's half-angle. 20 to 35 degrees make the best jet; much wider and it "
                                    'folds into a slug (an EFP) that reaches less far.'},
 'projectile.liner_thickness': {'min': 0, 'max': 20, 'step': 0.01, 'help': 'Liner wall. 0: 2.5 % of its diameter.'},
 'projectile.cap': {'help': "penetrating: a softer steel cap on an AP shot's nose spreads the blow so a hard core "
                            "doesn't shatter, and bites into sloped armour (APC). ballistic: a hollow windshield "
                            'over a blunt shot for less drag (APBC). both: APCBC.'},
 'projectile.fuze': {'help': 'impact: point-detonating, goes off on the face (HE, HEAT). delay: goes off a moment '
                             'later, behind thin armour if it got through. base: a base fuze, behind armour (APHE, '
                             'SAPHEI), or after the head has squashed (HESH). pyrotechnic: no fuze, the incendiary '
                             'flash sets the explosive off (Raufoss). time: bursts in the air at the fuze time. '
                             'Fuzes arm only past the arming distance.'},
 'projectile.fuze_delay': {'min': 0,
                           'max': 10,
                           'step': 0.01,
                           'help': 'How long after impact a delay or base fuze fires. With the speed it keeps, how '
                                   'far behind the plate it bursts.'},
 'projectile.fuze_time': {'min': 0,
                          'max': 30,
                          'step': 0.1,
                          'help': 'Time fuze: when it bursts (an airburst). Any other fuze: when it self-destructs '
                                  "if it hasn't hit anything (HEI-T's tracer burns down to a charge). 0: never."},
 'projectile.arming_distance': {'min': 0,
                                'max': 500,
                                'step': 1,
                                'help': 'The fuze arms this far from the muzzle; before that, it hits as an inert '
                                        'slug.'},
 'projectile.sabot_material': {'help': 'Sabot round: what the sabot is made of: aluminium (tank rounds), steel, or '
                                       'polymer (SLAP).'},
 'projectile.boom_length': {'min': 0,
                            'max': 1500,
                            'help': 'Finned: the tail boom between the body and the fins, reaching back into the '
                                    'charge.'},
 'projectile.mass': {'min': 1,
                     'max': 1500000,
                     'log': True,
                     'help': 'Heavier is slower but carries more momentum. For an APFSDS, the rod and its sabot '
                             'together.'},
 'projectile.penetrator_mass': {'min': 100,
                                'max': 60000,
                                'log': True,
                                'optional': True,
                                'help': 'APFSDS: the rod and fins, which fly on after the sabot has gone. Blank: 60 '
                                        '% of the launch mass.'},
 'projectile.penetrator_diameter': {'min': 5,
                                    'max': 100,
                                    'step': 0.1,
                                    'optional': True,
                                    'help': "APFSDS: the rod's diameter. Its sectional density sets how well it "
                                            'holds its speed downrange.'},
 'projectile.fin_span': {'min': 10,
                         'max': 400,
                         'optional': True,
                         'help': "APFSDS: across the fins at the rod's tail."},
 'projectile.fin_length': {'min': 10,
                           'max': 500,
                           'optional': True,
                           'help': 'APFSDS: how far the fins run along the rod.'},
 'projectile.sabot_length': {'min': 20, 'max': 1500, 'optional': True, 'help': 'APFSDS: the sabot along the rod.'},
 'projectile.sabot_offset': {'min': 0,
                             'max': 1500,
                             'optional': True,
                             'help': "APFSDS: from the rod's tail to the sabot's rear face, where the gas pushes. "
                                     'The fins reach back into the propellant.'},
 'projectile.shot_start_pressure': {'min': 5,
                                    'max': 100,
                                    'help': 'Base pressure needed to push the projectile into the rifling.'},
 'projectile.bore_resistance': {'min': 0, 'max': 40, 'help': 'Friction while the projectile travels down the bore.'},
 'projectile.engraving_pressure': {'min': 0,
                                   'max': 150,
                                   'help': 'Extra resistance while the rifling is cut into the projectile, at its '
                                           'peak. 0 leaves only the shot-start pressure.'},
 'projectile.length': {'min': 5, 'max': 2500, 'log': True, 'help': 'Base to tip.'},
 'projectile.ogive_length': {'min': 0, 'max': 1500, 'help': 'Length of the curved (tangent ogive) nose.'},
 'projectile.meplat_diameter': {'min': 0, 'max': 60, 'step': 0.05, 'help': 'Flat at the tip; 0 for a sharp point.'},
 'projectile.boat_tail_length': {'min': 0, 'max': 300, 'help': 'Tapered tail; 0 for a flat base.'},
 'projectile.boat_tail_angle': {'min': 0, 'max': 20, 'help': 'Taper angle of the boat tail.'},
 'projectile.ogive_radius_ratio': {'min': 1,
                                   'max': 4,
                                   'step': 0.01,
                                   'help': 'Nose curve radius ÷ the tangent-ogive radius. 1 is tangent; above 1 is a '
                                           'secant ogive, with a visible step where it meets the body.'},
 'projectile.hollow_point_diameter': {'min': 0,
                                      'max': 6,
                                      'step': 0.05,
                                      'help': 'Cavity in the tip; 0 for none. The meplat is widened if needed to fit '
                                              'it.'},
 'projectile.hollow_point_depth': {'min': 0, 'max': 15, 'step': 0.1, 'help': 'How deep the hollow point goes.'},
 'projectile.cannelure_position': {'min': 0,
                                   'max': 1500,
                                   'step': 0.1,
                                   'help': 'Crimp groove: distance from the base to its centre.'},
 'projectile.cannelure_width': {'min': 0, 'max': 60, 'step': 0.05, 'help': 'Width of the crimp groove; 0 for none.'},
 'projectile.cannelure_depth': {'min': 0, 'max': 10, 'step': 0.01, 'help': 'Depth of the crimp groove.'},
 'projectile.jacket_thickness': {'min': 0,
                                 'max': 30,
                                 'step': 0.01,
                                 'help': "Metal jacket over a core, or a shell's wall; 0 for a solid projectile of "
                                         'one metal.'},
 'projectile.core_material': {'help': "Core under the jacket, or the metal of a solid projectile or a sabot round's "
                                      'rod: lead, mild or hardened steel, copper, brass, aluminium, titanium, '
                                      'tungsten alloy, tungsten carbide, depleted uranium, or sintered copper '
                                      '(frangible: it turns to dust on steel).'},
 'projectile.drag_model': {'help': 'Reference drag curve for the trajectory: G7 for boat-tailed spitzers, G1 for '
                                   'flat-based bullets and shells, LR for a fin-stabilised long rod (with the BC its '
                                   'sectional density).'},
 'projectile.ballistic_coefficient': {'min': 50,
                                      'max': 3000,
                                      'log': True,
                                      'optional': True,
                                      'help': 'Mass ÷ (form factor × diameter²) against the drag model. Leave blank '
                                              'to estimate it from the shape (1 lb/in² = 703 kg/m²).'},
 'projectile.exposed_core_length': {'min': 0,
                                    'max': 15,
                                    'step': 0.1,
                                    'help': 'Soft point: the jacket stops this far from the tip, leaving the core '
                                            'bare. Needs a jacket.'},
 'propellant.composition': {'help': 'Fills force, covolume, γ, density, burn law and molar mass from the library. '
                                    'Values you type still win.'},
 'propellant.grain': {'help': 'Sets the form function (χ, λ, μ and the sliver phase) from the grain size below. '
                              'Blank: use χ, λ, μ as typed.'},
 'propellant.charge_mass': {'min': 0.1,
                            'max': 500000,
                            'log': True,
                            'step': 0.01,
                            'help': 'Powder charge. Must fit in the chamber as a solid.'},
 'propellant.force': {'min': 700, 'max': 1300, 'help': 'Energy per kilogram (impetus): R × flame temperature.'},
 'propellant.covolume': {'min': 0.5,
                         'max': 1.5,
                         'step': 0.01,
                         'help': 'Volume taken up by the gas molecules (Noble–Abel).'},
 'propellant.gamma': {'min': 1.15, 'max': 1.4, 'step': 0.005, 'help': 'Ratio of specific heats of the hot gas.'},
 'propellant.density': {'min': 1000, 'max': 2000, 'help': 'Density of the solid grains.'},
 'propellant.web': {'min': 0.05,
                    'max': 10,
                    'log': True,
                    'step': 0.01,
                    'help': 'Grain thickness that burns away. Thinner burns faster.'},
 'propellant.burn_rate_coeff': {'min': 1e-10,
                                'max': 1e-07,
                                'log': True,
                                'help': 'a in the burn law r = a·pⁿ. Higher burns faster.'},
 'propellant.burn_rate_exp': {'min': 0.5,
                              'max': 1.1,
                              'step': 0.01,
                              'help': 'n in the burn law r = a·pⁿ: how strongly pressure speeds the burn.'},
 'propellant.form_chi': {'min': 0.5,
                         'max': 1.5,
                         'step': 0.01,
                         'help': 'Grain shape χ. χ·(1+λ+μ) must equal 1 (for a multi-perforated grain, the slivers '
                                 'burn after that).'},
 'propellant.form_lambda': {'min': -0.5,
                            'max': 0.5,
                            'step': 0.01,
                            'help': 'Grain shape λ: below 0 burns degressively, 0 neutrally.'},
 'propellant.form_mu': {'min': -0.5,
                        'max': 0.5,
                        'step': 0.01,
                        'help': 'Grain shape μ: the z² term of the form function. 0 for a tube; 1/3 for a sphere.'},
 'propellant.grain_length': {'min': 0,
                             'max': 1000,
                             'step': 0.01,
                             'help': 'Grain length (tube, flake side, or multi-perf length). 0 if unused.'},
 'propellant.grain_diameter': {'min': 0,
                               'max': 60,
                               'step': 0.01,
                               'help': 'Outer diameter of a multi-perforated grain. 0 to derive it from the web.'},
 'propellant.perforation_diameter': {'min': 0,
                                     'max': 5,
                                     'step': 0.01,
                                     'help': 'Bore of each perforation in a multi-perforated grain. 0 if unused.'},
 'propellant.molar_mass': {'min': 18,
                           'max': 32,
                           'step': 0.1,
                           'help': 'Molar mass of the product gas (muzzle blast only).'},
 'propellant.flash_suppressant': {'help': 'Potassium salt in the grains. Its potassium keeps the gas from reigniting '
                                          'in the air (the secondary flash), at a little impetus and more smoke. '
                                          'Potassium nitrate is an oxidizer: it costs no impetus.'},
 'propellant.suppressant_fraction': {'min': 0,
                                     'max': 5,
                                     'step': 0.1,
                                     'help': 'Share of the charge mass that is the suppressant. A percent or two is '
                                             'usual. Force and molar mass above are for the powder without it.'},
 'ignition.pressure': {'min': 0,
                       'max': 20,
                       'help': 'Chamber pressure the primer produces. With the two-phase grain bed, it sets how much '
                               'hot gas the primer jets in.'},
 'ignition.duration': {'min': 0.01,
                       'max': 2,
                       'step': 0.01,
                       'help': "Two-phase grain bed: how long the primer's flash lasts as it jets through the flash "
                               'hole.'},
 'ignition.grain_ignition_temperature': {'min': 350,
                                         'max': 900,
                                         'step': 1,
                                         'help': 'Two-phase grain bed: the surface temperature at which a grain '
                                                 'lights. Higher spreads the flame more slowly.'},
 'action.chain_rate': {'min': 50,
                       'max': 1000,
                       'step': 1,
                       'help': 'Chain gun: the rate the motor would drive the chain at with nothing to move. Loaded, '
                               'it fires a little slower.'},
 'action.motor_power': {'min': 100,
                        'max': 200000,
                        'log': True,
                        'help': "Chain gun: the motor's peak power. Its force falls linearly with the chain's speed, "
                                "so a weak motor slows (or stalls) as the bolt's corners and the belt load it. "
                                "Rotary, electric: the same, its torque falling with the rotor's speed; hydraulic: "
                                "its power at the supply's flow limit, full torque below it."},
 'action.drive_mass': {'min': 0,
                       'max': 300,
                       'step': 0.1,
                       'help': "Chain gun: the motor's rotor, gears and chain as felt at the master link. A "
                               'flywheel: more carries the bolt round its corners with less slowing. Rotary: the '
                               'motor and gears (or a gas slide) as felt at the bolt circle; more spins up slower.'},
 'action.rotary_layout': {'help': 'Rotary: gatling, a cluster of barrels turning together, each with its own bolt '
                                  'riding a cam, firing as it reaches the top (M61, M134, GAU-8); revolver, one '
                                  'barrel fed by a drum of chambers turning behind it, each chamber rammed as it '
                                  'comes up (BK-27).'},
 'action.rotary_drive': {'help': 'Rotary: electric, a DC motor whose torque falls with speed up to the rated rate; '
                                 'it runs on to clear the last cases, then brakes. hydraulic, a hydraulic motor '
                                 "whose valve opens over the valve time, full torque until the supply's flow runs "
                                 "out at the rated rate. gas, the gun's own gas: each barrel that has fired drives a "
                                 'piston that turns the rotor through a cam, started by a starter cartridge; it '
                                 "settles where the gas's work matches its losses. recoil, the barrels' recoil turns "
                                 'the rotor through a cam and a one-way clutch, also started by a starter.'},
 'action.barrels': {'min': 2,
                    'max': 12,
                    'step': 1,
                    'help': 'Rotary Gatling: barrels in the cluster. Each fires once a turn, so the rotor turns rate '
                            '/ barrels times a minute.'},
 'action.chambers': {'min': 3,
                     'max': 8,
                     'step': 1,
                     'help': 'Rotary revolver: chambers in the drum. Each fires once a turn.'},
 'action.rotary_rate': {'min': 100,
                        'max': 15000,
                        'log': True,
                        'step': 10,
                        'help': "Rotary: the rate it is rated at: an electric motor's free speed (it fires a little "
                                "slower under load), a hydraulic drive's flow limit, or a self-driven gun's design "
                                'rate (above which it warns of running away).'},
 'action.rotor_inertia': {'min': 0.001,
                          'max': 50,
                          'log': True,
                          'step': 0.001,
                          'optional': True,
                          'help': 'Rotary: the barrel cluster (or drum) and its rotor about its axis, empty. Blank: '
                                  "the barrels' steel at the cluster radius, with the rotor half as much again."},
 'action.cluster_radius': {'min': 10,
                           'max': 300,
                           'optional': True,
                           'help': "Rotary: from the rotor's axis to each bore (or chamber). Blank: the barrels "
                                   '(chambers) side by side round it.'},
 'action.dwell_angle': {'min': 10,
                        'max': 120,
                        'step': 1,
                        'help': 'Rotary: how far the rotor turns after a shot with that bolt still locked. The bore '
                                'must blow down in that time: at a high rate it is short.'},
 'action.cam_lever': {'min': 1,
                      'max': 500,
                      'log': True,
                      'help': 'Rotary, gas: how far the gas piston moves per radian of the rotor; with the gas '
                              'stroke, it sets how far the rotor turns before the cylinder vents. Recoil: how far '
                              'the barrels recoil per radian.'},
 'action.recoil_stroke': {'min': 1,
                          'max': 300,
                          'help': 'Rotary, recoil drive: how far the barrels recoil in the receiver, against their '
                                  'spring (Return spring rate and preload), turning the rotor as they go.'},
 'action.starter_energy': {'min': 0,
                           'max': 5000,
                           'log': False,
                           'help': "Rotary, gas or recoil drive: the starter cartridge's (or the charging handle's) "
                                   'work on the rotor, bringing the first round up to fire. Too little, and it never '
                                   'reaches a speed at which the gun can drive itself.'},
 'action.rotor_damping': {'min': 0,
                          'max': 10,
                          'step': 0.01,
                          'help': "Rotary: drag on the rotor that grows with its speed (air, oil, a slide's buffer). "
                                  'A self-driven gun settles at a lower rate with more.'},
 'action.valve_time': {'min': 0,
                       'max': 2000,
                       'help': 'Rotary, hydraulic drive: how long its valve takes to open fully, so how gently it '
                               'spins up.'},
 'action.chain_width': {'min': 30,
                        'max': 300,
                        'optional': True,
                        'help': "Chain gun: the track's width, across which the bolt dwells in battery (and open at "
                                'the back). A wider track holds the breech locked longer after the shot.'},
 'action.sprocket_radius': {'min': 5,
                            'max': 100,
                            'optional': True,
                            'help': "Chain gun: the track's corners. Tighter corners jerk the bolt harder."},
 'action.motor_rpm': {'min': 100,
                      'max': 60000,
                      'step': 100,
                      'help': 'Chain gun: how fast the motor spins with no load. The gearbox steps it down to the '
                              "sprocket, so this sets the pitch of the motor's whine (only the sound uses it)."},
 'action.pinion_teeth': {'min': 6,
                         'max': 100,
                         'step': 1,
                         'help': "Chain gun: teeth on the gearbox's first pinion, on the motor's shaft. Their "
                                 "meshing whines at this many times the motor's speed (only the sound uses it)."},
 'action.drive_chain_pitch': {'min': 2,
                              'max': 100,
                              'step': 0.1,
                              'help': "Chain gun: the drive chain's link pitch. Each link landing on the sprocket "
                                      'ticks, so a finer chain buzzes higher (only the sound uses it).'},
 'action.cam_travel': {'min': 20,
                       'max': 1500,
                       'help': "Sliding wedge: how much of the gun's run-out, before battery, the opening cam on the "
                               'cradle takes to drive the block down.'},
 'action.extractor_ratio': {'min': 0.5,
                            'max': 10,
                            'step': 0.1,
                            'help': 'Sliding wedge: the extractors are levers struck by the opening block; the case '
                                    'leaves this many times faster than the block hits them.'},
 'action.locking': {'help': 'Short recoil: block, a locking block that drops out from under the slide as the barrel '
                            "stops (Walther, Beretta); tilt, the barrel's breech dropping on a link or cam out of "
                            "the slide's recesses (Browning: 1911, Glock). Only the 3D view uses it."},
 'action.striker_mass': {'min': 2,
                         'max': 20,
                         'step': 0.1,
                         'help': "Striker-fired: the striker (firing pin) and its spring's moving share. Heavier "
                                 'hits harder for the same spring, but takes longer to get there.'},
 'action.striker_spring_preload': {'min': 0,
                                   'max': 30,
                                   'step': 0.1,
                                   'help': 'Striker spring force with the striker forward on the primer.'},
 'action.striker_spring_rate': {'min': 0,
                                'max': 8,
                                'step': 0.01,
                                'help': 'How much the striker spring stiffens per mm it is compressed.'},
 'action.striker_travel': {'min': 2,
                           'max': 12,
                           'step': 0.1,
                           'help': 'How far the striker is drawn back from forward to fully cocked: with the spring, '
                                   'it sets the strike energy.'},
 'action.striker_precock': {'min': 0,
                            'max': 1,
                            'step': 0.01,
                            'help': "Share of the striker's travel the closing slide cocks it (the trigger bar holds "
                                    'its lug while the slide runs on). The slide has to compress the striker spring '
                                    'that far into battery; the trigger does the rest.'},
 'action.cylinder_mass': {'min': 50,
                          'max': 800,
                          'help': 'Revolver: the empty cylinder. With its rounds it is what the hand has to spin up '
                                  'a chamber per shot, and what the cylinder stop has to catch.'},
 'action.cylinder_radius': {'min': 5,
                            'max': 30,
                            'step': 0.1,
                            'optional': True,
                            'help': "Revolver: from the cylinder's axis to each chamber's. Blank: just far enough "
                                    'out for the rims to clear each other.'},
 'trigger.type': {'help': 'single_action: the pull only lets a cocked hammer go (the slide cocks it; a single-action '
                          "revolver's is cocked by the thumb). double_action: the first pull cocks the hammer and "
                          "lets it go, then the slide leaves it cocked (DA/SA); a double-action revolver's every "
                          'pull cocks it and turns the cylinder. double_action_only: every pull cocks it. striker: '
                          'the pull finishes cocking a striker the slide has part-cocked, and lets it go.'},
 'trigger.mode': {'help': 'semi: each shot is a pull of its own, the time between shots after the last once the '
                          "action is back in battery. auto: an automatic's burst, each shot fired as the closing "
                          'action trips the auto sear. A revolver is always fired a pull at a time.'},
 'trigger.pull': {'min': 5, 'max': 60, 'step': 0.5, 'help': 'Single-action (or striker) pull weight.'},
 'trigger.travel': {'min': 0.5,
                    'max': 20,
                    'step': 0.1,
                    'help': 'How far the trigger moves on a single-action (or striker) pull.'},
 'trigger.da_pull': {'min': 20,
                     'max': 100,
                     'step': 0.5,
                     'help': "Double-action pull weight: the trigger draws the hammer back (and turns a revolver's "
                             'cylinder) as it goes.'},
 'trigger.da_travel': {'min': 5,
                       'max': 25,
                       'step': 0.1,
                       'help': 'How far the trigger moves on a double-action pull.'},
 'trigger.pull_time': {'min': 30,
                       'max': 600,
                       'step': 1,
                       'help': 'How long the shooter takes over a double-action pull, or to thumb back a '
                               "single-action hammer. A revolver's hand turns the cylinder over the middle of it, so "
                               'a quicker pull spins the cylinder onto its stop harder.'},
 'trigger.split': {'min': 50,
                   'max': 2000,
                   'step': 1,
                   'help': 'Time from one shot to the next when the shooter fires as fast as they can (semi, and '
                           'every revolver). A self-loader also waits for its action to be back in battery.'},
 'feed.loading': {'help': 'Cylinder: swing_out, the cylinder swings out on its crane, the ejector star throws every '
                          'case out at once and a speedloader puts the rounds in; gate, one chamber at a time '
                          'through the loading gate, the ejector rod punching each case out.'},
 'action.type': {'help': "rotary: a rotary gun, a Gatling's cluster of barrels or a revolver cannon's drum of "
                         "chambers, turned by a motor, its own gas or its barrels' recoil, every barrel (chamber) "
                         'firing as it reaches the top (see the Rotary fields; Feed = belt or linkless). revolver: '
                         "the rounds sit in a cylinder that the hammer's cocking turns a chamber on; nothing moves "
                         'under the shot, and gas escapes through the gap to the barrel (Barrel › cylinder gap; Feed '
                         '= cylinder). chain: a chain gun, whose motor drives the bolt round a track, dwelling '
                         'locked in battery and open at the back, so the shot does not work the action. '
                         "sliding_wedge: a cannon's vertical sliding-block breech, opened as the gun runs out on its "
                         'recoil system (Hold = mount). bolt: worked by hand. gas: gas tapped from the barrel drives '
                         'a piston and the bolt carrier. direct_impingement: the gas runs down a thin tube into the '
                         "carrier itself, which the locked bolt's tail drives back like a piston in a cylinder "
                         '(AR-15). blowback: an unlocked bolt held shut only by its mass and spring. short_recoil: '
                         'barrel and slide recoil locked together until the barrel stops (most pistols). '
                         'roller_delayed / lever_delayed: a light bolt head that has to drive a heavy carrier '
                         'several times faster through rollers or a lever, so it opens slowly. gas_delayed: gas from '
                         'a port by the chamber pushes a piston on the slide forwards, holding it shut until the '
                         'pressure falls.'},
 'action.gun_mass': {'min': 0.5,
                     'max': 200000,
                     'log': True,
                     'step': 0.01,
                     'help': 'The whole gun unloaded, bolt included. Heavier recoils slower and softer.'},
 'action.bolt_mass': {'min': 50,
                      'max': 3000000,
                      'log': True,
                      'help': "The part that cycles: bolt and carrier (and piston), or a pistol's slide. A blowback "
                              'bolt has to be heavy enough to stay shut while the pressure is high.'},
 'action.bolt_travel': {'min': 20,
                        'max': 2000,
                        'log': True,
                        'optional': True,
                        'help': 'How far the bolt can go back before it hits the rear stop. Blank: just enough to '
                                'pick up the next round, plus 8 mm.'},
 'action.spring_rate': {'min': 0,
                        'max': 500,
                        'step': 0.01,
                        'help': 'Stiffness of the return spring that closes the bolt again.'},
 'action.spring_preload': {'min': 0, 'max': 100000, 'help': 'Return spring force with the bolt closed.'},
 'action.unlock_travel': {'min': 0.5,
                          'max': 20,
                          'step': 0.1,
                          'optional': True,
                          'help': 'Gas and direct impingement: how far the carrier moves before it unlocks the bolt. '
                                  'Short recoil: how far the barrel recoils before it stops and unlocks. '
                                  'Roller/lever delayed: how far the carrier moves before the rollers are in and the '
                                  'delay ends. Later unlocking leaves less pressure in the chamber.'},
 'action.delay_ratio': {'min': 1,
                        'max': 12,
                        'step': 0.1,
                        'optional': True,
                        'help': 'Roller/lever delayed: how much faster the carrier moves than the bolt head while '
                                'the delay lasts. The head feels the carrier as ratio² times its mass, so a higher '
                                'ratio holds the breech shut longer. 1 is a plain blowback.'},
 'action.bolt_head_mass': {'min': 20,
                           'max': 1000,
                           'optional': True,
                           'help': 'Roller/lever delayed: the bolt head, out of the bolt mass above (the rest is the '
                                   'carrier). Blank: a fifth of it.'},
 'action.barrel_mass': {'min': 50,
                        'max': 4000,
                        'optional': True,
                        'help': 'Short recoil only: the barrel moves with the slide until it unlocks. Blank: worked '
                                "out from the barrel's steel."},
 'action.feed_force': {'min': 0,
                       'max': 100,
                       'help': 'Drag on the bolt while it strips a round from the magazine and pushes it into the '
                               'chamber.'},
 'action.friction': {'min': 0,
                     'max': 5000,
                     'step': 0.5,
                     'help': "Drag on the bolt group all the way along: its rails, and the tilt a gas piston's "
                             "off-axis push gives the carrier. Slows the cycle; much more than the spring's preload "
                             "and the bolt won't close."},
 'action.hammer': {'help': 'Simulate the hammer: the carrier rides over it and cocks it (its spring and inertia slow '
                           'the carrier), the sear holds it, and in a burst the closing carrier trips it and the '
                           'next shot fires when it reaches the firing pin. Off: each shot of a burst fires 3 ms '
                           'after the bolt is home.'},
 'action.hammer_inertia': {'min': 10,
                           'max': 300,
                           'step': 1,
                           'help': "The hammer's moment of inertia about its pivot. Heavier falls slower but hits "
                                   'harder for the same spring.'},
 'action.hammer_spring_torque': {'min': 0.05,
                                 'max': 1.5,
                                 'step': 0.01,
                                 'help': 'Hammer spring torque with the hammer down on the firing pin.'},
 'action.hammer_spring_rate': {'min': 0,
                               'max': 1.5,
                               'step': 0.01,
                               'help': "How much the hammer spring's torque grows per radian the hammer is cocked "
                                       'back.'},
 'action.hammer_angle': {'min': 10,
                         'max': 120,
                         'step': 1,
                         'help': 'How far the hammer swings back from the firing pin to where the sear holds it. The '
                                 'carrier pushes it 15 % further.'},
 'action.hammer_cock_travel': {'min': 3,
                               'max': 80,
                               'step': 0.5,
                               'help': 'Carrier travel over which it pushes the hammer down. Shorter is a steeper '
                                       'cam: a harder push on the carrier, over less distance.'},
 'action.hammer_trip_travel': {'min': 0,
                               'max': 5,
                               'step': 0.05,
                               'help': 'How far from battery the closing carrier trips the auto sear (and picks the '
                                       'hammer up going back). If the carrier bounces back further than this as the '
                                       'hammer arrives, the hammer lands on it and fails to fire.'},
 'action.hammer_friction': {'min': 0,
                            'max': 0.6,
                            'step': 0.01,
                            'help': "Friction coefficient between the hammer's face and the carrier riding over it."},
 'action.rate_reducer_inertia': {'min': 0,
                                 'max': 500,
                                 'step': 1,
                                 'help': "The AKM's rate reducer: a weighted lever the hammer has to swing out of "
                                         'its way at the start of its fall. It delays the hammer by a few ms so the '
                                         "carrier's bounce in battery has died before it arrives. 0 for none."},
 'action.rate_reducer_angle': {'min': 0,
                               'max': 60,
                               'step': 1,
                               'help': "How much of the hammer's fall the rate reducer's lever rides along."},
 'action.rear_restitution': {'min': 0,
                             'max': 1,
                             'step': 0.01,
                             'help': 'How much of its speed the bolt keeps when it bounces off the rear stop (a '
                                     'buffer absorbs more: lower).'},
 'action.battery_restitution': {'min': 0,
                                'max': 1,
                                'step': 0.01,
                                'help': 'How much the bolt bounces back as it slams shut.'},
 'action.gas_port_position': {'min': 5,
                              'max': 1200,
                              'optional': True,
                              'help': 'Where the gas port is, as projectile travel from its seat. Closer to the '
                                      'chamber: more pressure, sooner. Blank: 75 % of the way to the muzzle (10 % '
                                      'for gas-delayed).'},
 'action.gas_port_diameter': {'min': 0.3,
                              'max': 4,
                              'step': 0.01,
                              'help': 'The port that bleeds gas into the cylinder. The main tuning knob: too small '
                                      'short-strokes, too big batters the gun.'},
 'action.piston_diameter': {'min': 4,
                            'max': 25,
                            'step': 0.1,
                            'help': 'Piston the gas pushes on. Bigger turns the same pressure into more force.'},
 'action.gas_volume': {'min': 0.05,
                       'max': 10,
                       'step': 0.01,
                       'help': 'Gas cylinder with the piston forward. Bigger fills to a lower pressure.'},
 'action.gas_stroke': {'min': 1,
                       'max': 60,
                       'step': 0.1,
                       'help': 'How far the piston is driven before the cylinder vents and the carrier coasts on. '
                               'Gas-delayed: how far the slide opens, pushing the piston into the cylinder, before '
                               'it vents.'},
 'action.gas_tube_length': {'min': 50,
                            'max': 600,
                            'optional': True,
                            'help': 'Direct impingement: the tube from the gas block back to the carrier key. '
                                    'Longer: the gas arrives later and cooler. Blank: from the port back to the case '
                                    'head, plus a case length.'},
 'action.gas_tube_diameter': {'min': 0.8,
                              'max': 4,
                              'step': 0.05,
                              'help': 'Direct impingement: the bore of the gas tube (and key). Narrower: more '
                                      'friction, so the carrier gets less of the gas.'},
 'feed.type': {'help': 'single_stack: one column of rounds. double_stack: two staggered columns (the top round '
                       'changes side every shot). quad_stack: two double stacks side by side under a double-stack '
                       'funnel. drum: a short tower over a spiral of rounds turned by a sprung rotor. belt: linked '
                       'rounds drawn across a feed tray by a cam on the bolt group, through a feed lever and slide '
                       "in the top cover (a chain gun's feeder is driven off its chain instead). dual_belt: a belt "
                       'from each side, feeding from the selected one. hand: a loader rams each round in from the '
                       "ready rack. cylinder: a revolver's, a chamber for each round (Action = revolver). linkless: "
                       "a rotary gun's chute or conveyor of unlinked rounds from its drum (Action = rotary). Tank "
                       "guns' autoloaders (Action = sliding_wedge), each ramming the next round once the breech has "
                       "opened: az, the T-72's and T-90's electromechanical carousel under the turret floor, "
                       'two-piece rounds in two-tier cassettes, the gun brought to its loading angle while the '
                       "carousel turns and a lift raises the cassette; mz, the T-64's and T-80's hydraulic carousel, "
                       'the charges upright round its outside, with a stub catcher; bustle, a conveyor of unitary '
                       "rounds in the turret bustle behind a blast door (the Leclerc's electric, the Type 90's "
                       "electromechanical); oscillating, an oscillating turret's two revolver drums (AMX-13), "
                       "elevating with the gun, the rammer's spring cocked by the recoil. A box magazine curves as "
                       "much as the case's taper makes its stack; in a handgun's grip it rakes back with it."},
 'feed.capacity': {'min': 1,
                   'max': 250,
                   'step': 1,
                   'optional': True,
                   'help': "Rounds it holds (each belt of a dual feed; a loader's ready rack; a revolver's chambers; "
                           "an autoloader's carousel, conveyor or drums). Blank: 10 single, 30 double, 60 quad, 75 "
                           'drum, 100 belt, 15 by hand, 6 chambers, 22 AZ, 28 MZ, 22 bustle, 12 oscillating.'},
 'feed.feed_angle': {'min': -20,
                     'max': 30,
                     'step': 0.5,
                     'optional': True,
                     'help': "How far the feed lips tip the round's nose towards the bore. Too steep and its tip "
                             'stubs on the barrel face beyond the chamber; too shallow and it nosedives under (or '
                             'digs into) the feed ramp. Blank: aimed so the tip meets the bore axis.'},
 'feed.ramp_angle': {'min': 5,
                     'max': 80,
                     'step': 1,
                     'help': 'Slope of the feed ramp from the bore axis. A round that meets it more squarely than '
                             'the friction angle allows digs in instead of sliding up it.'},
 'feed.spring_empty': {'min': 0,
                       'max': 100,
                       'step': 0.5,
                       'optional': True,
                       'help': 'Magazine spring force on the follower with the magazine empty.'},
 'feed.spring_full': {'min': 0,
                      'max': 150,
                      'step': 0.5,
                      'optional': True,
                      'help': 'Magazine spring force on the stack when full. It has to lift the whole stack into the '
                              "bolt's path between the bolt passing the round and coming back for it; too weak and "
                              'the bolt rides over the round.'},
 'feed.follower_mass': {'min': 0,
                        'max': 300,
                        'step': 1,
                        'optional': True,
                        'help': 'The follower (for a drum, its rotor as felt at the feed lips), lifted with the '
                                'rounds.'},
 'feed.friction': {'min': 0,
                   'max': 1,
                   'step': 0.01,
                   'help': 'Friction of the top round on the bolt and the feed lips: the bolt drags this times the '
                           'spring force while it is over the magazine.'},
 'feed.hold_open': {'help': 'The follower lifts the bolt catch on an empty magazine, holding the bolt open. Off: the '
                            'bolt closes on an empty chamber.'},
 'feed.link_mass': {'min': 0, 'max': 20, 'step': 0.1, 'help': 'Belt: mass of each link.'},
 'feed.belt_hang': {'min': 0,
                    'max': 1500,
                    'help': 'Belt: how far it hangs from the feed tray to the ground, where the rest lies. The feed '
                            'lever lifts its weight every shot, which slows the carrier.'},
 'feed.belt_cam_start': {'min': 1,
                         'max': 150,
                         'optional': True,
                         'help': 'Belt: carrier travel at which the feed cam starts drawing the belt across.'},
 'feed.belt_cam': {'min': 2,
                   'max': 150,
                   'optional': True,
                   'help': 'Belt: carrier travel over which it draws one link. Shorter is a steeper cam: the belt '
                           'hits the carrier harder.'},
 'feed.select': {'help': 'Dual belt: which of the two belts feeds. The other stays loaded.'},
 'feed.drive': {'help': 'Autoloader: what drives its moves. electric: servo motors, each move one smooth stroke (the '
                        "Leclerc's). electromechanical: a motor driving through clutches, gears, cams and chains, "
                        "each move clutched in and braked out (the T-72's AZ, the Type 90's). hydraulic: a pump "
                        "running all through the cycle, valves switching each move in (the T-64's and T-80's MZ). "
                        "spring: springs cocked by the recoil (an oscillating turret's rammer). Blank: the type's "
                        'own.'},
 'feed.ammunition': {'help': 'Autoloader: two_piece rams the projectile, then the charge behind it (the 125 mm '
                             "carousels' separate-loading rounds, in two tiers of each cassette); unitary rams the "
                             'whole round at once. Blank: two-piece in a carousel, unitary otherwise.'},
 'feed.load_angle': {'min': -10,
                     'max': 20,
                     'step': 0.1,
                     'optional': True,
                     'help': 'Autoloader: the elevation the gun is brought to and locked at while it loads, so the '
                             "breech lines up with the rammer (the T-72's and T-80's 3°). An oscillating turret's "
                             "drums elevate with the gun, so it loads wherever the gun is. Blank: the type's."},
 'feed.gun_elevation': {'min': -10,
                        'max': 30,
                        'step': 0.1,
                        'help': 'Autoloader: where the gun is laid when it fires. The further from the loading '
                                'angle, the longer it takes to come down to load and go back.'},
 'feed.elevation_rate': {'min': 0.5,
                         'max': 40,
                         'step': 0.1,
                         'help': "Autoloader: how fast the gun's elevation drive moves it to the loading angle and "
                                 'back.'},
 'feed.index_steps': {'min': 0,
                      'max': 28,
                      'step': 1,
                      'help': 'Autoloader: how many positions the carousel or conveyor turns to bring the chosen '
                              'round up (the shorter way round). 1 is the next round, as when firing the same kind '
                              'again; a different kind can be half the carousel away.'},
 'feed.drive_power': {'min': 0.1,
                      'max': 30,
                      'step': 0.1,
                      'optional': True,
                      'help': 'Autoloader: the power of each of its drives. A weak drive is slow with a full '
                              'carousel or a heavy cassette, and stalls if it cannot lift its load at all. Blank: '
                              "the type's."},
 'feed.ram_speed': {'min': 0.5,
                    'max': 6,
                    'step': 0.05,
                    'optional': True,
                    'help': "Autoloader: the rammer's top speed. It lets each piece go short of the chamber; a "
                            'projectile has to arrive at 1.2 m/s or more to wedge its driving band into the forcing '
                            "cone, or it can slide back out at the loading angle. Blank: the type's."},
 'appearance.style': {'help': 'rifle: a sporting stock round a turned receiver. ar15: aluminium upper and lower, '
                              'rail, A-frame front sight, round handguard, buffer tube and collapsible stock. ak: '
                              'stamped receiver and dust cover, gas tube and wooden handguards, curved magazine, '
                              "wooden stock. autocannon: a chain gun's box receiver, drive and feeder on a cradle "
                              "and pedestal. tank: a tank gun's breech ring and wedge, cradle and recoil cylinders, "
                              'thermal sleeve and bore evacuator. Handguns: 1911, a steel slide and frame, grip '
                              'safety, spur hammer and wooden grips; beretta, an open-top slide over the barrel on '
                              'an aluminium frame; polymer, a squared-off slide on a polymer frame; revolver, a '
                              "double-action revolver's frame, swing-out cylinder, full-lug barrel and ventilated "
                              "rib; single_action, a single-action army's frame, loading gate, ejector rod and "
                              'one-piece grip. Rotary guns: rotary, a plain barrel cluster (or drum) in its housing; '
                              'm134, the Minigun; m61, the Vulcan; gau8, the Avenger and its drum; gsh623; slostin, '
                              "on its tripod; bk27, the Mauser revolver cannon. The action's moving parts follow the "
                              'action type whatever the style.'},
 'mount.stroke': {'min': 5,
                  'max': 2000,
                  'log': True,
                  'help': 'How far the gun can recoil in its cradle before it hits the recoil stop.'},
 'mount.spring_rate': {'min': 0,
                       'max': 5,
                       'step': 0.01,
                       'help': "A soft mount's recoil spring: the force rises this much per mm of recoil."},
 'mount.spring_preload': {'min': 0,
                          'max': 1000,
                          'step': 0.1,
                          'help': "The recoil spring's force with the gun in battery: it holds the gun against its "
                                  'front stop.'},
 'mount.damping': {'min': 0, 'max': 200, 'step': 0.1, 'help': 'A linear damper between the gun and the cradle.'},
 'mount.friction': {'min': 0,
                    'max': 200,
                    'step': 0.01,
                    'help': "The cradle's slides and the cylinders' seals. Too much and the gun won't run out into "
                            'battery.'},
 'mount.recuperator_pressure': {'min': 0,
                                'max': 40,
                                'step': 0.1,
                                'help': "The recuperator's gas in battery: compressed further as the gun recoils, it "
                                        'runs the gun out again. 0 for none.'},
 'mount.recuperator_volume': {'min': 0.5,
                              'max': 300,
                              'log': True,
                              'step': 0.1,
                              'help': "The recuperator's gas in battery. Smaller stiffens as the gun recoils."},
 'mount.recuperator_area': {'min': 5, 'max': 3000, 'log': True, 'help': "The recuperator's piston."},
 'mount.buffer_area': {'min': 0,
                       'max': 3000,
                       'help': "The hydraulic buffer's piston, which drives oil through its orifice. 0 for none."},
 'mount.buffer_orifice': {'min': 5,
                          'max': 20000,
                          'log': True,
                          'help': "The buffer's orifice at the start of recoil. Smaller brakes harder: the force "
                                  'goes as (area of the piston / area of the orifice)² × speed².'},
 'mount.buffer_orifice_end': {'min': 1,
                              'max': 20000,
                              'log': True,
                              'optional': True,
                              'help': 'The orifice at full stroke: a throttling rod closes it down as the gun slows, '
                                      'so the braking force stays nearly level. Blank: the same as at the start.'},
 'mount.counter_orifice': {'min': 5,
                           'max': 20000,
                           'log': True,
                           'optional': True,
                           'help': "The orifice the oil returns through as the gun runs out. Blank: the buffer's."},
 'mount.counter_buffer': {'min': 0,
                          'max': 500,
                          'help': 'Over this last part of the run-out the counter-recoil buffer closes the return '
                                  'orifice to a tenth, easing the gun into battery.'},
 'mount.oil_density': {'min': 700, 'max': 1000, 'help': "The buffer's oil."},
 'mount.stop_restitution': {'min': 0,
                            'max': 1,
                            'step': 0.01,
                            'help': 'How much the gun bounces off the recoil stop, if it reaches it.'},
 'mount.elevation_stiffness': {'min': 0.1,
                               'max': 5000,
                               'log': True,
                               'step': 0.1,
                               'help': 'How stiffly the elevation gear holds the cradle against the jump of the '
                                       'shot.'},
 'mount.elevation_damping': {'min': 0, 'max': 50000, 'help': 'How quickly the elevation gear settles the jump.'},
 'action.bore_height': {'min': 0,
                        'max': 500,
                        'step': 0.5,
                        'help': "Bore axis above where the recoil is taken (the shoulder, or a handgun's web of the "
                                'hand). The higher the bore, the more the muzzle rises. A straight-line stock has '
                                "almost none; a revolver's bore sits high over the hand."},
 'action.cg_distance': {'min': 20,
                        'max': 8000,
                        'log': True,
                        'help': "From the butt (a handgun's web of the hand) to the gun's centre of mass. Sets its "
                                'inertia against muzzle rise.'},
 'action.radius_of_gyration': {'min': 20,
                               'max': 10000,
                               'log': True,
                               'help': "How spread out the gun's mass is, for turning about its centre of mass. "
                                       'About a quarter of its length.'},
 'muzzle_device.type': {'help': 'none: a bare muzzle. brake: plates that catch the jet and vent it sideways through '
                                'slots, pulling the gun forwards. suppressor: a closed can of baffles that holds the '
                                'gas back and cools it. flash_hider: an open-ended cage of prongs whose bore flares '
                                'out, so the jet expands before it meets the air instead of ending in a shock that '
                                'reheats it. All are solved in 2D (axisymmetric) for a few ms after exit.'},
 'muzzle_device.length': {'min': 20,
                          'max': 5000,
                          'log': True,
                          'optional': True,
                          'help': 'Overall length. Blank: 8 bores for a brake, 23 for a suppressor, 6 for a flash '
                                  'hider.'},
 'muzzle_device.outer_diameter': {'min': 12,
                                  'max': 2000,
                                  'log': True,
                                  'optional': True,
                                  'help': 'Tube diameter. A bigger can holds more gas and quiets more.'},
 'muzzle_device.baffles': {'min': 1,
                           'max': 20,
                           'step': 1,
                           'optional': True,
                           'help': 'Plates the jet meets. More baffles: more chambers to fill, more steel to cool '
                                   'on. Flash hider: the number of prongs (3D view only; the 2D solver uses the vent '
                                   'opening).'},
 'muzzle_device.bore_clearance': {'min': 0,
                                  'max': 30,
                                  'step': 0.05,
                                  'help': 'How much bigger the baffle holes are than the bore. Tighter catches more '
                                          'gas.'},
 'muzzle_device.wall': {'min': 0.5,
                        'max': 100,
                        'log': True,
                        'step': 0.1,
                        'help': 'Thickness of the tube and the baffles (at least one 2D cell is drawn).'},
 'muzzle_device.blast_chamber': {'min': 5,
                                 'max': 2000,
                                 'log': True,
                                 'optional': True,
                                 'help': 'Suppressor: the open space before the first baffle, where the jet first '
                                         'expands.'},
 'muzzle_device.baffle_angle': {'min': 0,
                                'max': 60,
                                'help': '0 for flat plates; cone baffles lean back towards the muzzle and turn the '
                                        'gas outwards.'},
 'muzzle_device.vent_fraction': {'min': 0.05,
                                 'max': 0.95,
                                 'step': 0.01,
                                 'help': 'Brake: how much of the circumference the side slots open. Bigger vents '
                                         'dump more gas sideways. Flash hider: the slots between the prongs.'},
 'muzzle_device.flare_angle': {'min': 0,
                               'max': 20,
                               'step': 0.5,
                               'help': 'Flash hider: the half-angle its bore opens at towards the front. A wider '
                                       'cone lets the jet expand more gradually.'},
 'muzzle_device.mass': {'min': 10,
                        'max': 2000000,
                        'log': True,
                        'optional': True,
                        'help': 'Added to the gun. Blank: the steel the 2D geometry draws.'},
 'solver.device_resolution': {'min': 2,
                              'max': 12,
                              'step': 2,
                              'help': '2D cells across the bore (rounded to an even number). 4 takes a few seconds; '
                                      'each doubling takes about 8x longer.'},
 'solver.device_time': {'min': 0.5,
                        'max': 10,
                        'step': 0.1,
                        'help': 'How long after exit the muzzle device is solved in 2D. After that it is a venting '
                                'vessel.'},
 'solver.gas_port_2d': {'help': "Find the gas port's discharge coefficient from a 2D solution of the port (a second "
                                'or two). Off: 0.8.'},
 'solver.plume_resolution': {'min': 2,
                             'max': 8,
                             'step': 2,
                             'help': '2D cells across the bore at the muzzle for the flash and smoke (rounded to an '
                                     'even number; cells grow further out). 2 takes a few seconds; 4 matches the '
                                     'device grid and takes 4–5x longer.'},
 'solver.plume_time': {'min': 0.5,
                       'max': 10,
                       'step': 0.1,
                       'help': 'How long after exit the flash and smoke are solved in 2D. After that the cloud is '
                               'carried on as a growing, thinning puff.'},
 'shooter.stance': {'help': 'shoulder: held into a shoulder, which gives like a spring and damper, with some of the '
                            'body moving with the gun. hands: a handgun held out in the hands, the arms giving like '
                            'a spring and the wrists resisting the muzzle flip; the bore height is then over the web '
                            'of the hand, and the hands and forearms are the body mass. free: nothing holds it (free '
                            "recoil, the standard comparison). mount: the gun recoils on its mount's recoil system "
                            '(the Mount section), and the gun mass is what recoils.'},
 'shooter.body_mass': {'min': 0,
                       'max': 30,
                       'step': 0.1,
                       'help': 'How much of the shooter moves with the gun: shoulder, arms and some torso.'},
 'shooter.shoulder_stiffness': {'min': 1,
                                'max': 100,
                                'step': 0.1,
                                'help': 'How stiffly the shoulder pushes back as the gun drives into it.'},
 'shooter.shoulder_damping': {'min': 0,
                              'max': 3000,
                              'help': 'How much the shoulder soaks up the recoil (versus springing it back).'},
 'shooter.hold_stiffness': {'min': 0,
                            'max': 1000,
                            'help': 'How hard the hold (cheek, grip, support hand) resists the muzzle rising.'},
 'shooter.hold_damping': {'min': 0,
                          'max': 100,
                          'step': 0.1,
                          'help': 'How quickly the hold settles the muzzle back down.'},
 'solver.cells': {'min': 10,
                  'max': 1000,
                  'step': 1,
                  'help': 'Finite-volume cells in the fluid model. More is slower but sharper.'},
 'solver.cfl': {'min': 0.1, 'max': 0.9, 'step': 0.01, 'help': 'Time step as a fraction of the stability limit.'},
 'solver.max_time': {'min': 1, 'max': 200, 'help': "Give up if the projectile hasn't left by then."},
 'solver.record_every': {'min': 1, 'max': 50, 'step': 1, 'help': 'Fluid steps between recorded samples.'},
 'solver.wall_losses': {'help': 'Friction and heat loss to the barrel while the projectile is in the bore (always on '
                                'during blowdown). Lowers velocity a few %; reports barrel heating.'},
 'solver.two_phase': {'help': 'Fluid model: the grains move with the gas, drag on it and pack against the '
                              "projectile, and they light only as the primer's hot gas reaches and heats them. Off: "
                              'every grain is alight from the start and stays where it was loaded.'},
 'solver.lumped_dt': {'min': 0.01, 'max': 1, 'step': 0.01, 'help': 'Fixed time step of the lumped model.'},
 'sound.distance': {'min': 0, 'max': 200, 'step': 0.1, 'help': "0 puts you at the shooter's ear."},
 'sound.angle': {'min': -180, 'max': 180, 'step': 1, 'help': '0 is downrange, 90 to the right, 180 behind.'},
 'sound.facing': {'min': -180, 'max': 180, 'step': 1, 'help': 'Which way the listener looks: 0 downrange.'},
 'sound.listener_height': {'min': 0, 'max': 3, 'step': 0.01, 'help': 'Ear height above the ground.'},
 'sound.muzzle_height': {'min': 0, 'max': 3, 'step': 0.01, 'help': 'Muzzle height above the ground.'},
 'sound.temperature': {'min': -40, 'max': 50, 'step': 0.5, 'help': 'Air temperature (sets the speed of sound).'},
 'sound.humidity': {'min': 0, 'max': 100, 'step': 1, 'help': 'Relative humidity (sets the air absorption).'},
 'sound.pressure': {'min': 50, 'max': 110, 'step': 0.1, 'help': 'Air pressure.'},
 'sound.blast_cells': {'min': 100, 'max': 2000, 'step': 1, 'help': 'Cells in the spherical blast solver.'},
 'sound.blast_radius': {'min': 0.5, 'max': 10, 'step': 0.1, 'help': 'Outer edge of the blast solver.'},
 'sound.blast_time': {'min': 5,
                      'max': 100,
                      'step': 1,
                      'help': 'How long after exit the blast and blowdown are simulated.'},
 'sound.convection_mach': {'min': 0,
                           'max': 1,
                           'step': 0.01,
                           'help': 'How hard the gas cloud is thrown forward (louder ahead).'},
 'sound.sample_rate': {'min': 8000, 'max': 192000, 'step': 1000, 'help': 'Audio sample rate.'}}
