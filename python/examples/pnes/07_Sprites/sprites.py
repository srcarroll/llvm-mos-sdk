from pmos import pnes, PMOSFunc

# tiny star made from one tile
gsprite = pnes.ppu.global_meta_sprite("sprite", [[pnes.ppu.SpriteData(tile=0)]])

# medium star made from 4 tiles
gmetasprite = pnes.ppu.global_meta_sprite(
    "metasprite",
    [
        [pnes.ppu.SpriteData(tile=1), pnes.ppu.SpriteData(tile=1, flip_hz=True)],
        [pnes.ppu.SpriteData(tile=17), pnes.ppu.SpriteData(tile=17, flip_hz=True)],
    ],
)

# large star made from 7 tiles
gmetasprite1 = pnes.ppu.global_meta_sprite(
    "metasprite1",
    # fmt: off
    [
        [None,                         pnes.ppu.SpriteData(tile=3),                                        None],
        [pnes.ppu.SpriteData(tile=18), pnes.ppu.SpriteData(tile=19), pnes.ppu.SpriteData(tile=18, flip_hz=True)],
        [pnes.ppu.SpriteData(tile=34), pnes.ppu.SpriteData(tile=35), pnes.ppu.SpriteData(tile=34, flip_hz=True)],
    ],
    # fmt: on
)


@PMOSFunc
def main():
    # screen off
    pnes.ppu.ppu_off()

    # load the palettes
    pnes.ppu.set_background_palette(
        15,
        # greys
        [0, 16, 48],
    )

    pnes.ppu.set_sprite_palette(
        15,
        # black, black yellow
        [15, 15, 40],
    )

    # use the second set of tiles for sprites
    # both bg and sprite are set to 0 by default
    pnes.ppu.bank_spr(1)

    # This can also be a global python var.
    # It makes no difference for the NES program since it is a compile-time constant
    text = "Sprites"

    # This is a compile-time loop and therefore will be compiled as unrolled.
    # If you want it to compile as an actual loop, then `text` needs to be
    # an actual SSA `Value` and replace this loop with something like `pnes.InfinitLoop`.
    # But the functionality for that kind of loop does not exist in `pnes` yet.
    for i, t in enumerate(text):
        # `ord` gets the ascii value of a character,
        # which, by construction, is the index of the corresponding
        # tile index in `Alpha.chr`
        pnes.ppu.set_tile_at(ord(t), 10 + i, 14)

    # turn on screen
    pnes.ppu.ppu_on()

    # get global meta sprites as local variables
    sprite = pnes.ppu.get_global_meta_sprite(gsprite)
    metasprite = pnes.ppu.get_global_meta_sprite(gmetasprite)
    metasprite1 = pnes.ppu.get_global_meta_sprite(gmetasprite1)

    # all share same Y, which increases every frame
    # set initial Y position
    init_y_pos = pnes.create_index(64)

    with pnes.InfiniteLoopOp() as loop:
        # infinite loop

        # wait till beginning of the frame
        pnes.ppu.wait_nmi()
        # the sprites are pushed from a buffer to the OAM during nmi

        # clear all sprites from sprite buffer
        pnes.ppu.oam_clear()

        # increment Y by loop count (starting at zero)
        y_pos = pnes.add(init_y_pos, loop.iteration)

        # push a single sprite
        pnes.ppu.set_meta_sprite_at(sprite, 136, y_pos)
        # push a metasprite
        pnes.ppu.set_meta_sprite_at(metasprite, 160, y_pos)
        # and another
        pnes.ppu.set_meta_sprite_at(metasprite1, 192, y_pos)

    return pnes.create_index(0)
